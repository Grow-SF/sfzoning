import json
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from sfzmaps.zonereader import borders, city, energy, grid, labels, lots, measures, paths, report, runs, solve, table

SHAPE = (70, 100)                       # grid rows, columns: 280 x 400 ft
COLUMNS, ROWS, SIDE = 8, 5, 40.0        # 40 lots, 40-ft squares, touching
DISTRICT = ("RH-1",) * 3 + ("RH-2",) * 3 + ("NC-1",) * 2     # each column's district
LABELLED = (1, 4, 6)                    # the column of each district's one print, in the middle row
NAMES = np.array(["NC-1", "RH-1", "RH-2"])


def _lot(column: int, row: int) -> int:
    return row * COLUMNS + column


def _quarter(column: int, row: int) -> int:
    """nw 0, ne 1, sw 2, se 3: the left four columns are west, the top two rows north."""
    return (row >= 2) * 2 + (column >= 4)


def _write_prints(lab_lot, street, xy=None, file=None) -> None:
    n = len(lab_lot)
    if xy is None:
        xy = np.zeros((n, 2), dtype=float)
    pd.DataFrame({
        "sheet": ["p01"] * n,
        "x": xy[:, 0],
        "y": xy[:, 1],
        "lab_lot": np.asarray(lab_lot, np.int32),
        "street": np.asarray(street, bool),
    }).to_parquet(file or paths.PRINTS_DIR / "prints.parquet")


def _write_codenet_scores(
    top_code: list[str],
    top_prob: list[float],
    p_not: list[float] | None = None,
    p_leader: list[float] | None = None,
    dx_ft: list[float] | None = None,
    dy_ft: list[float] | None = None,
    folder: Path | None = None,
) -> None:
    n = len(top_code)
    tc = np.asarray(top_code, dtype=object)
    tp = np.asarray(top_prob, dtype=np.float32)
    pn = np.full(n, 0.01, dtype=np.float32) if p_not is None else np.asarray(p_not, dtype=np.float32)
    pl = np.zeros(n, dtype=np.float32) if p_leader is None else np.asarray(p_leader, dtype=np.float32)
    dx = np.zeros(n, dtype=np.float32) if dx_ft is None else np.asarray(dx_ft, dtype=np.float32)
    dy = np.zeros(n, dtype=np.float32) if dy_ft is None else np.asarray(dy_ft, dtype=np.float32)
    aft = np.column_stack([dx, dy]).astype(np.float32)
    dest = Path(folder or paths.CODENET_DIR)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "scores.npz", top_code=tc, top_prob=tp, p_not=pn, p_leader=pl, arrow_ft=aft)


UNDER = [_lot(c, 2) for c in LABELLED]     # the lot under each print's text


def _solved(run: str, q: str) -> np.ndarray:
    R = np.load(city.run_file(run, f"-{q}"), allow_pickle=True)
    return R["names"].astype(str)[R["pred"]]


def _write_walls(folder: Path, odds) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for q in paths.QUARTERS:
        np.savez(folder / f"walls_{q}.npz", lo_ab=np.asarray(odds, np.float32))


@pytest.fixture
def synthetic_city(tmp_path, monkeypatch):
    """A city of 40 lots (8 columns x 5 rows) in three districts by column, one print in each district read right
    with CodeNet confidence 0.95, and walls the reader never saw (NaN: a line everywhere)."""
    for module, name in ((paths, "PAGE_DIR"), (paths, "LOTS_DIR"), (paths, "PRINTS_DIR"), (paths, "CODENET_DIR"),
                         (runs, "WALLS_DIR"), (runs, "SOLVE_DIR"), (runs, "EXPERIMENTS_DIR"),
                         (paths, "TABLE_DIR"), (paths, "REVIEWS_DIR")):
        monkeypatch.setattr(module, name, tmp_path / name.lower())
        (tmp_path / name.lower()).mkdir()
    for name in ("SOLVE", "SCORING"):
        monkeypatch.setattr(runs, f"{name}_PRINTS_FILE", paths.PRINTS_DIR / "prints.parquet")
    monkeypatch.setattr(grid, "HEIGHT", SHAPE[0])
    monkeypatch.setattr(grid, "WIDTH", SHAPE[1])
    cells = [(c, r) for r in range(ROWS) for c in range(COLUMNS)]
    boxes = [shapely.box(grid.X0 + 40 + c * SIDE, grid.Y1 - 40 - (r + 1) * SIDE,
                         grid.X0 + 40 + (c + 1) * SIDE, grid.Y1 - 40 - r * SIDE) for c, r in cells]
    t = gpd.GeoDataFrame({"blklot": [f"{r:02d}{c:02d}" for c, r in cells], "zoning": [DISTRICT[c] for c, _ in cells]},
                         geometry=boxes, crs="EPSG:2227")
    known, codes = table.known_and_codes(t)
    lot, grown = lots.lot_rasters(t, SHAPE)
    pairs = lots.neighbour_pairs(lot, grown)
    np.savez(paths.LOTS_DIR / "lots.npz", lot=lot, grown=grown, pairs=pairs, scored=known, known=known,
             quarter=np.array([_quarter(c, r) for c, r in cells], np.int8), table=codes)
    t.to_parquet(paths.LOTS_DIR / "table.parquet")
    (paths.TABLE_DIR / table.CORRECTIONS_FILE).write_text("group,verdict,pass,A,B,lots,blklots\n")
    under = [_lot(c, 2) for c in LABELLED]
    centroids = lots.lot_centroids(t.geometry.values)
    _write_prints(under, [False] * 3, xy=centroids[under])
    _write_codenet_scores(["RH-1", "RH-2", "NC-1"], [0.95, 0.95, 0.95], p_not=[0.01, 0.01, 0.01])
    _write_walls(runs.WALLS_DIR, np.full(len(pairs), np.nan))
    cv2.imwrite(str(paths.PAGE_DIR / "ink.png"), np.full(SHAPE, 255, np.uint8))
    city.city.cache_clear()
    borders.border_paths.cache_clear()
    yield city.city()
    city.city.cache_clear()
    borders.border_paths.cache_clear()


def test_true_border_walls_recover_the_table(synthetic_city, tmp_path):
    C = synthetic_city
    assert C.n == 40 and len(set(C.table.tolist())) == 3
    solve.solve_quarter("tb", "nw", true_borders=True)
    np.testing.assert_array_equal(_solved("tb", "nw"), C.table)
    both = C.known[C.a] & C.known[C.b]
    odds = np.where(both & (C.table[C.a] != C.table[C.b]), 6.0, -6.0)
    _write_walls(tmp_path / "true-walls", odds)
    solve.solve_quarter("walls", "se", walls_dir=tmp_path / "true-walls")
    np.testing.assert_array_equal(_solved("walls", "se"), C.table)
    solve.solve_quarter("again", "se", walls_dir=tmp_path / "true-walls")
    np.testing.assert_array_equal(_solved("again", "se"), _solved("walls", "se"))


def test_the_city_has_one_centroid_per_lot_even_for_a_lot_with_no_area(synthetic_city):
    t = gpd.read_parquet(paths.LOTS_DIR / "table.parquet")
    t.loc[5, "geometry"] = shapely.Polygon()
    t.to_parquet(paths.LOTS_DIR / "table.parquet")
    city.city.cache_clear()
    C = city.city()
    assert C.centroid.shape == (C.n, 2) and np.isnan(C.centroid[5]).all()
    others = np.delete(np.arange(C.n), 5)
    np.testing.assert_array_equal(C.centroid[others],
                                  shapely.get_coordinates(shapely.centroid(t.geometry.values[others])))


def test_city_scores_on_the_corrected_table_and_fits_on_the_raw_one(synthetic_city):
    (paths.TABLE_DIR / table.CORRECTIONS_FILE).write_text(
        "group,verdict,pass,A,B,lots,blklots\n0,A,1,NC-1,RH-1,1,0000\n")
    city.city.cache_clear()
    C = city.city()
    assert C.table[0] == "NC-1" and C.table_raw[0] == "RH-1"
    np.testing.assert_array_equal(np.delete(C.table, 0), np.delete(C.table_raw, 0))
    z = dict(np.load(paths.LOTS_DIR / "lots.npz"))
    z["table"] = z["table"][::-1]
    np.savez(paths.LOTS_DIR / "lots.npz", **z)
    city.city.cache_clear()
    with pytest.raises(ValueError, match="different codes"):
        city.city()


def test_wall_odds_are_one_per_pair_and_a_pair_never_read_is_a_line(synthetic_city, tmp_path):
    odds = np.full(len(synthetic_city.a), -2.0)
    odds[3] = np.nan
    _write_walls(tmp_path / "w", odds)
    got = city.wall_odds("ne", tmp_path / "w")
    assert got[3] == city.UNREAD_ODDS and np.all(np.delete(got, 3) == -2.0)
    _write_walls(tmp_path / "short", odds[:-1])
    with pytest.raises(ValueError, match="pairs"):
        solve.solve_quarter("short", "ne", walls_dir=tmp_path / "short")


def test_energy_charges_both_wall_directions():
    a, b, odds = np.array([0, 1]), np.array([1, 2]), np.array([-2.0, 3.0])
    U = np.zeros((3, 2))
    U[0, 1] = 0.5

    def e(codes, same_weight=1.0):
        return energy.energy(U, a, b, odds, np.array(codes), same_weight)

    assert e([0, 0, 1]) == 0.0
    assert e([0, 1, 1]) == 2.0 + 3.0
    assert e([0, 0, 0]) == 3.0
    assert e([0, 0, 0], same_weight=0.5) == 1.5
    assert e([1, 0, 1]) == 0.5 + 2.0


def test_readings_and_arrow_options_use_codenet_scores(synthetic_city):
    C = synthetic_city
    _write_prints([8, 9, 10], [False, False, False], xy=C.centroid[[8, 9, 10]])
    # Print 0 points east (+40 ft -> lot 9) with high leader confidence; print 2 has low p_code (rejected)
    _write_codenet_scores(
        ["RH-1", "NC-1", "RH-1"],
        [0.9, 0.85, 0.8],
        p_not=[0.02, 0.05, 0.95],
        p_leader=[0.85, 0.05, 0.0],
        dx_ft=[40.0, 0.0, 0.0],
        dy_ft=[0.0, 0.0, 0.0],
    )
    rd = labels.readings("nw", vocabulary={"NC-1", "RH-1", "RH-2"})
    assert set(rd.label.tolist()) == {0, 1}
    opts = labels.arrow_options("nw")
    assert 0 in opts and any(lot == 9 for lot, _, _ in opts[0])


def test_join_takes_each_lot_from_its_quarters_solve(synthetic_city):
    C = synthetic_city
    for k, q in enumerate(paths.QUARTERS):
        city.save_run(city.run_file("j", f"-{q}"), np.array([f"RH-{100 * k + i}" for i in range(C.n)]))
    solve.join("j")
    assert set(C.quarter.tolist()) == {0, 1, 2, 3}
    assert city.load_run("j").tolist() == [f"RH-{100 * C.quarter[i] + i}" for i in range(C.n)]


def _right_but_lot_0(C) -> None:
    codes = C.table.astype(object).copy()
    codes[0] = "NC-1"
    city.save_run(city.run_file("r"), codes.astype(str))


def test_the_report_gives_six_measures_with_and_without_the_data_errors_against_j7(synthetic_city):
    C = synthetic_city
    _right_but_lot_0(C)
    np.savez(measures.data_errors_file(runs.solve_dir("r")), lots=np.array([0]))
    got = report.build_report("r", placement_summary={"labels": 3}, hole_causes={"BIG AREA": 0})
    left_out, every = got["measures"]["data_errors_left_out"], got["measures"]["every_lot"]
    assert set(report.J7) <= set(left_out) and set(report.J7) <= set(every) and got["j7"] == report.J7
    assert left_out["drawn_are_table_lines"] == 1.0 > every["drawn_are_table_lines"]
    assert left_out["lines_drawn"] == every["lines_drawn"] == 1.0
    assert left_out["wrong_lots"] == every["wrong_lots"] == 1 and left_out["incidents"] == every["incidents"] == 1
    assert got["wrong_lots_by_quarter"] == {"nw": 1, "ne": 0, "sw": 0, "se": 0}
    assert got["data_errors"] == {"parcels": 1, "j7_parcels": 33}
    md = report.markdown(got)
    assert "96.3%" in md and "8,625" in md and all(change in md for change in got["definition_changes"])


def test_a_report_written_again_at_another_time_is_the_same_bytes(synthetic_city, monkeypatch):
    import time
    _right_but_lot_0(synthetic_city)
    report.write_report(report.build_report("r", placement_summary={"labels": 3}, hole_causes={}))
    before = {f: (runs.solve_dir("r") / f).read_bytes() for f in ("report.json", "report.md")}
    monkeypatch.setattr(time, "time", lambda: 4e9)
    monkeypatch.setattr(time, "perf_counter", lambda: 4e9)
    city.city.cache_clear()
    report.write_report(report.build_report("r", placement_summary={"labels": 3}, hole_causes={}))
    assert {f: (runs.solve_dir("r") / f).read_bytes() for f in before} == before
    assert json.loads(before["report.json"])["run"] == "r"


def test_the_block_split_is_refused_when_labels_are_regrouped_between_blocks_with_the_same_totals(synthetic_city):
    from sfzmaps.zonereader import differences
    C = synthetic_city
    codes = C.table.astype(object).copy()
    codes[0] = "NC-1"
    codes = codes.astype(str)
    nothing = np.zeros(C.n, bool)
    measured = report.six_measures(codes, nothing)
    blocks = np.arange(C.n)
    nb = C.n
    split = differences.per_block(codes, blocks, nb)
    measures.check_block_split(split, blocks, codes, nothing, measured)
    swapped = blocks.copy()
    swapped[measures.Table(nothing).label_lot[0]] = blocks[0]
    regrouped = differences.per_block(codes, swapped, nb)
    assert regrouped["zoning"].sum() == split["zoning"].sum() and regrouped["right"].sum() == split["right"].sum()
    assert not np.array_equal(regrouped["zoning"], split["zoning"])
    with pytest.raises(AssertionError, match="grouped into blocks differently"):
        measures.check_block_split(regrouped, blocks, codes, nothing, measured)
    with pytest.raises(AssertionError, match="labels right per block"):
        measures.check_block_split(dict(split, right=np.zeros(nb)), blocks, codes, nothing, measured)


def test_the_report_scores_the_walls_by_quarter_against_the_scoring_table(synthetic_city, tmp_path):
    C = synthetic_city
    both = C.known[C.a] & C.known[C.b]
    _write_walls(tmp_path / "true", np.where(both & (C.table[C.a] != C.table[C.b]), 6.0, -6.0))
    before = report.walls_evaluation(tmp_path / "true")["held_out_log_loss"]
    assert before == pytest.approx({q: np.log1p(np.exp(-6.0)) for q in paths.QUARTERS}, abs=1e-6)
    (paths.TABLE_DIR / table.CORRECTIONS_FILE).write_text(
        "group,verdict,pass,A,B,lots,blklots\n0,A,1,NC-1,RH-1,1,0000\n")
    city.city.cache_clear()
    after = report.walls_evaluation(tmp_path / "true")["held_out_log_loss"]
    assert after["nw"] > before["nw"] and all(after[q] == before[q] for q in ("ne", "sw", "se"))


def test_a_quarter_log_is_the_same_bytes_at_another_time(synthetic_city, capsys, monkeypatch):
    import itertools
    import time
    solve.solve_quarter("t", "nw")
    first = capsys.readouterr().out
    ticks = itertools.count(1e9, 1000.0)
    monkeypatch.setattr(time, "time", lambda: next(ticks))
    monkeypatch.setattr(time, "perf_counter", lambda: next(ticks))
    solve.solve_quarter("t", "nw")
    assert first and capsys.readouterr().out == first


def test_an_experiment_writes_only_in_its_own_folder(synthetic_city):
    solve.solve_quarter("trial", "sw", keep_costs=True)
    assert sorted(p.name for p in (runs.EXPERIMENTS_DIR / "trial" / "runs").iterdir()) == [
        "trial-sw-costs.npz", "trial-sw.npz"]
    assert not any(runs.SOLVE_DIR.iterdir())
    np.savez(measures.data_errors_file(runs.SOLVE_DIR), lots=np.array([0, 1]))
    assert measures.data_error_lots(runs.solve_dir("trial")).sum() == 0
    assert measures.data_error_lots(runs.solve_dir(runs.FINAL_RUN)).sum() == 2


def test_the_stage_run_is_refused_other_walls_the_true_borders_or_no_compound_fusion(synthetic_city, tmp_path):
    _write_walls(tmp_path / "other", np.full(len(synthetic_city.a), -1.0))
    for kwargs in ({"walls_dir": tmp_path / "other"}, {"true_borders": True}, {"compound_fusion": False}):
        with pytest.raises(ValueError, match="zonereader-solve stage"):
            solve.solve_and_report(runs.FINAL_RUN, **kwargs)
        with pytest.raises(ValueError, match="zonereader-solve stage"):
            solve.solve_quarter(runs.FINAL_RUN, "nw", **kwargs)
    assert not any(runs.SOLVE_DIR.iterdir()) and not runs.SOLVE_DIR.with_name(".solve.part").exists()


def test_the_cli_keeps_hand_runs_out_of_the_stage_run(synthetic_city):
    from typer.testing import CliRunner

    from sfzmaps import cli
    got = CliRunner().invoke(cli.app, ["zonereader", "holes", "final", "--save-data-errors"])
    assert got.exit_code != 0 and "zonereader-solve stage's run" in got.output
    assert not any(runs.SOLVE_DIR.iterdir())


def test_the_solve_runs_in_a_process_pinned_to_one_thread(synthetic_city, monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps import cli, threads
    solved, reruns = [], []
    monkeypatch.setattr(solve, "solve_and_report", lambda run, walls, true_borders, compound_fusion=False:
                        solved.append((run, walls, true_borders, compound_fusion)) or {"run": run})
    monkeypatch.setattr(report, "markdown", lambda found: "the report")
    monkeypatch.setattr(threads, "run_pinned", lambda argv: reruns.append(argv) or 0)
    runner = CliRunner()
    for k, v in threads.ONE_THREAD.items():
        monkeypatch.setenv(k, v)
    assert runner.invoke(cli.app, ["zonereader", "solve", "final"]).exit_code == 0
    assert runner.invoke(cli.app, ["zonereader", "solve", "trial", "--no-compound-fusion"]).exit_code == 0
    assert solved == [("final", None, False, True), ("trial", None, False, False)] and not reruns
    monkeypatch.delenv("OMP_NUM_THREADS")
    assert runner.invoke(cli.app, ["zonereader", "solve", "trial", "--walls", "w", "--true-borders"]).exit_code == 0
    assert runner.invoke(cli.app, ["zonereader", "solve", "trial", "--no-compound-fusion"]).exit_code == 0
    assert reruns == [["zonereader", "solve", "trial", "--walls", "w", "--true-borders", "--compound-fusion"],
                      ["zonereader", "solve", "trial", "--no-compound-fusion"]]
    for args in (["solve", "final", "--walls", "w"], ["solve", "walls-context"], ["solve", "final", "--no-compound-fusion"]):
        assert runner.invoke(cli.app, ["zonereader", *args]).exit_code != 0, args
    assert len(reruns) == 2 and len(solved) == 2


FAKE_QUARTER = '''
import os, sys
import numpy as np
run, q, folder = sys.argv[3], sys.argv[4], sys.argv[sys.argv.index("--folder") + 1]
os.makedirs(os.path.join(folder, "runs"), exist_ok=True)
np.savez(os.path.join(folder, "runs", f"{run}-{q}.npz"), names=np.array(["RH-1"]),
         pred=np.zeros(int(os.environ["FAKE_LOTS"]), np.int64))
print(f"{q}: solved, threads {os.environ.get('VECLIB_MAXIMUM_THREADS')} {os.environ.get('OMP_NUM_THREADS')}")
print(f"{q}: a library's warning", file=sys.stderr)
'''


def test_a_quarters_log_holds_what_it_prints_and_its_warnings_go_to_the_console(synthetic_city, tmp_path,
                                                                                 monkeypatch, capfd):
    import sys
    script = tmp_path / "fake_quarter.py"
    script.write_text(FAKE_QUARTER)
    monkeypatch.setattr(solve.threads, "sfzmaps_command", lambda: [sys.executable, str(script)])
    monkeypatch.setenv("FAKE_LOTS", str(synthetic_city.n))
    solve.solve_all("t", folder=tmp_path / "out")
    for q in paths.QUARTERS:
        assert (tmp_path / "out" / "runs" / f"t-{q}.log").read_text() == f"{q}: solved, threads 1 1\n"
    err = capfd.readouterr().err
    assert all(f"{q}: a library's warning" in err for q in paths.QUARTERS)
    assert city.load_run("t", tmp_path / "out").tolist() == ["RH-1"] * synthetic_city.n


def test_the_compound_fusion_option_adds_its_move_to_the_search_loop_and_eight_rounds(monkeypatch):
    from sfzmaps.zonereader import search
    calls = []
    for name in ("region_moves", "compound_moves", "compound_fusion_moves", "expansion_moves"):
        monkeypatch.setattr(search, name, lambda *args, name=name, **kw: calls.append(name) or args[5])
    falling = iter(range(10 ** 6, 0, -1))
    monkeypatch.setattr(solve.E, "energy", lambda *args: float(next(falling)))
    rd = labels.Readings(np.array([0]), np.array([0]), np.array([0.9]), np.array([0]), np.array([False]),
                         ["RH-1", "RH-2"])
    a, b, odds = np.array([0]), np.array([1]), np.array([-1.0])
    for on, rounds in ((False, 4), (True, 8), (None, 8)):
        calls.clear()
        kw = {"same_weight": 1.0} if on is None else {"same_weight": 1.0, "compound_fusion": on}
        solve.solve_joint(2, a, b, odds, rd, log=lambda s: None, **kw)
        on = on is not False
        one_round = ["region_moves", "compound_moves"] + ["compound_fusion_moves"] * on + ["expansion_moves"]
        assert calls == ["expansion_moves"] * 2 + one_round * rounds


FAKE_QUARTER_ARGS = '''
import os, sys
import numpy as np
run, q, folder = sys.argv[3], sys.argv[4], sys.argv[sys.argv.index("--folder") + 1]
os.makedirs(os.path.join(folder, "runs"), exist_ok=True)
np.savez(os.path.join(folder, "runs", f"{run}-{q}.npz"), names=np.array(["RH-1"]),
         pred=np.zeros(int(os.environ["FAKE_LOTS"]), np.int64))
print(f"{q}: " + " ".join(a for a in sys.argv[5:] if a.startswith("--") and a != "--folder"))
'''


def test_each_quarters_process_gets_the_compound_fusion_option(synthetic_city, tmp_path, monkeypatch):
    import sys
    script = tmp_path / "fake_quarter.py"
    script.write_text(FAKE_QUARTER_ARGS)
    monkeypatch.setattr(solve.threads, "sfzmaps_command", lambda: [sys.executable, str(script)])
    monkeypatch.setenv("FAKE_LOTS", str(synthetic_city.n))
    for on, flags in ((False, "--no-compound-fusion"), (True, "--compound-fusion")):
        solve.solve_all("t", compound_fusion=on, folder=tmp_path / "out")
        for q in paths.QUARTERS:
            assert (tmp_path / "out" / "runs" / f"t-{q}.log").read_text() == f"{q}: {flags}\n"


def test_the_cli_passes_the_compound_fusion_option_to_a_quarters_solve(synthetic_city, monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps import cli
    got = []
    monkeypatch.setattr(solve, "solve_quarter", lambda *args, **kw: got.append((args, kw)))
    for extra, on in (([], True), (["--no-compound-fusion"], False), (["--compound-fusion"], True)):
        assert CliRunner().invoke(cli.app, ["zonereader", "solve-quarter", "trial", "nw", *extra]).exit_code == 0
        assert got[-1][1]["compound_fusion"] is on
