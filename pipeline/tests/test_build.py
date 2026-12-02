import json
import sys
import threading
import time

import pytest

from sfzmaps import build, config
from sfzmaps.districts.series import SERIES
from sfzmaps.place import switch


@pytest.fixture
def on_the_per_sheet_warp(monkeypatch):
    """1964, the example of an edition still placed by the per-sheet warp (`warp-1964`, `edition-1964` publishing its
    own tiles), is not in `switch.SWITCHED` for the test, whatever the real set is."""
    monkeypatch.setattr(switch, "SWITCHED", switch.SWITCHED - {"1964"})


def test_every_series_is_in_exactly_one_stage():
    table = build.stages()
    owned = [s for st in table.values() for s in st.series]
    assert sorted(owned) == sorted(SERIES) and len(owned) == len(set(owned))
    # shared comes last and needs the old stages only: not the saved reads' images (no output is made
    # from them), not the warp stages (the old pipeline's merge doesn't read them) and not the solver's,
    # but the maps it publishes from their solves, and the switched series' publishing (publish-<S>)
    from sfzmaps.districts import solved
    assert list(table)[-1] == "shared" and set(table["shared"].upstream) == {
        n for n in table if n not in ("shared", "saved-reads", *build.RECORDED) and not n.startswith("warp-")
        and not table[n].command} | {solved.stage_name(s) for s in solved.SOLVED} | {
        f"publish-{s}" for s in switch.SWITCHED}


def test_a_period_reads_heights_before_zoning_and_never_special_use(on_the_per_sheet_warp):
    st = build.stages()["period-1980-1990"]
    assert st.districts == ("1980-1990-height", "1980-1990-zoning")
    assert build.stage_commands("period-1980-1990")[-2:] == [
        ["districts", "--series", "1980-1990-height"], ["districts", "--series", "1980-1990-zoning"]]
    assert build.stage_commands("edition-1964") == [
        ["run", "--year", "1964"], ["paper", "--year", "1964"], ["districts", "--series", "1964"]]
    assert build.stage_commands("shared") == [["districts", "--shared"]]


def test_committed_dvc_yaml_is_the_generated_one():
    assert build.dvc_yaml_path().read_text() == build.dvc_yaml(), \
        "run `uv run sfzmaps build --write-dvc-yaml`"


def test_dvc_yaml_is_the_same_with_no_data(tmp_path, monkeypatch):
    # a fresh clone writes (and checks) dvc.yaml before anything is pulled
    from sfzmaps import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "data" / "work")
    assert build.dvc_yaml() == build.dvc_yaml_path().read_text()


def test_a_stage_that_tiles_a_zoning_series_declares_the_page_table(on_the_per_sheet_warp):
    # `stitch.layer_sheets` reads inputs/page_kinds.csv, so editing a page's type makes these stages stale: an edition
    # on the per-sheet warp and a period's zoning series are tiled by their stage; a switched series' stage does not
    # tile (publish-<S> does), a height-only period never reads the table
    t = build.stages()
    for name in ("edition-1964", "period-1990-1996"):
        assert "inputs/page_kinds.csv" in build.stage_deps(t[name]), name
    assert "inputs/page_kinds.csv" not in build.stage_deps(t["edition-1921"])
    assert "inputs/page_kinds.csv" in build.stage_deps(t["publish-1921"])


def test_stage_deps_are_per_series_and_skip_the_editor(on_the_per_sheet_warp):
    st = build.stages()["edition-1964"]
    deps = build.stage_deps(st)
    assert "inputs/1964" in deps and "inputs/1921" not in deps and "data/raw" in deps
    assert not any(d.startswith("src/sfzmaps/editor") or d.endswith("build.py") for d in deps)
    assert build.stage_outs(st) == ["data/work/1964", "data/out/1964"]
    assert "data/out/1975/districts" in build.stage_deps(build.stages()["shared"])
    assert "data/out/1980-1990-height/districts" not in build.stage_deps(build.stages()["shared"])


def test_status_keys_with_or_without_a_path_prefix():
    j = json.dumps({"pipeline/dvc.yaml:edition-1921": [], "shared": [], "raw.dvc": []})
    assert build.stale_stages(j) == {"edition-1921", "shared"}
    assert build.stale_stages("{}") == set() == build.stale_stages("")


def test_plan_adds_downstream_and_limits_to_targets(monkeypatch):
    # 1948 stands for a series placed per sheet whose warp has only its own solver downstream (no text detector reads
    # it), as it was before it was switched
    monkeypatch.setattr(switch, "SWITCHED", frozenset({"1921"}))
    t = build.stages()
    # an SU map's warp: no solver reads it (every other warp has its series' solver stages downstream)
    su, su2 = "warp-1980-1990-su", "warp-1990-1996-su"
    assert build.plan_run({su}, None, t) == [su]
    assert build.plan_run({"edition-1948"}, None, t) == []        # the old stages are frozen
    assert build.plan_run({su, su2}, [su], t) == [su]
    assert build.plan_run(set(), [su], t) == []
    assert build.plan_run(set(), [su], t, force=True) == [su]
    # a series' warp reruns its solver
    assert build.plan_run({"warp-1948"}, None, t) == ["warp-1948", *(f"solver-{p}-1948" for p in
                                                                    ("page", "lots", "prints", "labels", "walls",
                                                                     "solve"))]
    with pytest.raises(ValueError):
        build.plan_run(set(), ["edition-1999"], t)


def _table():
    S = build.Stage
    return {"a": S("a", (), ()), "b": S("b", (), ()), "c": S("c", (), ()),
            "z": S("z", (), (), ("a", "b", "c"))}


def test_build_runs_in_parallel_up_to_jobs_and_downstream_after_upstream():
    live, peak, seen = 0, 0, []
    lock = threading.Lock()

    def run(n):
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
            seen.append(("start", n))
        time.sleep(0.05)
        with lock:
            live -= 1
            seen.append(("end", n))

    commits = []
    res = build.run_build(["a", "b", "c", "z"], _table(), 2, run_stage=run, commit=commits.append)
    assert res.ok and sorted(res.ran) == ["a", "b", "c", "z"] and peak == 2
    assert seen.index(("start", "z")) > max(seen.index(("end", n)) for n in "abc")
    assert sorted(commits) == ["a", "b", "c", "z"]


def test_a_failed_stage_is_not_recorded_and_its_downstream_is_skipped():
    def run(n):
        if n == "b":
            raise build.StageFailed("boom")

    commits = []
    res = build.run_build(["a", "b", "c", "z"], _table(), 3, run_stage=run, commit=commits.append)
    assert not res.ok and set(res.failed) == {"b"} and res.skipped == ["z"]
    assert sorted(commits) == ["a", "c"]


def test_inputs_changing_mid_build_stop_recording():
    calls = iter([None, "code or inputs changed during the build"])
    commits = []
    res = build.run_build(["a", "b", "z"], _table(), 1, run_stage=lambda n: None,
                          commit=commits.append, guard=lambda: next(calls, "changed"))
    assert commits == ["a"] and "b" in res.failed and res.skipped == ["z"]


def _chain():
    """a -> b -> c, and d beside them"""
    S = build.Stage
    return {"a": S("a", (), ()), "b": S("b", (), (), ("a",)), "c": S("c", (), (), ("b",)), "d": S("d", (), ())}


def test_a_stage_planned_only_for_its_upstream_is_checked_again_once_that_is_recorded():
    events = []
    still_stale = {"b": False, "c": True}         # a ran and changed nothing b reads; c changed on its own

    def recheck(n):
        events.append(("recheck", n))
        return still_stale[n]

    res = build.run_build(["a", "b", "c"], _chain(), 1, run_stage=lambda n: events.append(("run", n)),
                          commit=lambda n: events.append(("commit", n)), recheck=recheck, must_run={"a"})
    # b is asked again only after a is recorded; up to date, it doesn't run, and c (its downstream) is asked in turn
    assert events == [("run", "a"), ("commit", "a"), ("recheck", "b"), ("recheck", "c"), ("run", "c"),
                      ("commit", "c")]
    assert res.ok and res.ran == ["a", "c"] and res.fresh == ["b"] and not res.skipped


def test_stale_stages_always_run_and_a_clean_upstream_frees_its_downstream():
    asked = []
    res = build.run_build(["a", "b", "c", "d"], _chain(), 2, run_stage=lambda n: None, commit=lambda n: None,
                          recheck=lambda n: asked.append(n) or False, must_run={"a", "c", "d"})
    assert asked == ["b"] and sorted(res.ran) == ["a", "c", "d"] and res.fresh == ["b"] and res.ok
    # without must_run (and without recheck) every planned stage runs, as before
    res = build.run_build(["a", "b", "c"], _chain(), 1, run_stage=lambda n: None, commit=lambda n: None)
    assert res.ran == ["a", "b", "c"] and res.fresh == []


def test_a_stage_whose_upstream_failed_is_skipped_not_checked_again():
    def run(n):
        if n == "a":
            raise build.StageFailed("boom")

    res = build.run_build(["a", "b", "c"], _chain(), 1, run_stage=run, commit=lambda n: None,
                          recheck=lambda n: pytest.fail("not asked"), must_run={"a"})
    assert set(res.failed) == {"a"} and res.skipped == ["b", "c"] and res.fresh == []


class _Done:
    def __init__(self, returncode, stdout):
        self.returncode, self.stdout, self.stderr = returncode, stdout, ""


def test_the_second_status_asks_dvc_about_that_stage_alone():
    calls = []

    def dvc(*args, check=True):
        calls.append(args)
        return {"solver-lots": _Done(0, "{}"),
                "solver-prints": _Done(0, json.dumps({"dvc.yaml:solver-prints": [
                    {"changed deps": {"data/solver/lots": "modified"}}]})),
                "solver-labels": _Done(1, "")}[args[-1]]

    assert build.still_stale("solver-lots", dvc) == (False, [])
    assert build.still_stale("solver-prints", dvc) == (True, ["data/solver/lots"])
    assert build.still_stale("solver-labels", dvc) == (True, [])       # a status that fails: run it
    assert calls == [("status", "--json", n) for n in ("solver-lots", "solver-prints", "solver-labels")]


def test_a_build_asks_dvc_again_about_the_stages_after_a_stale_one(monkeypatch, tmp_path, capsys):
    import types
    table = _chain()
    yaml = tmp_path / "dvc.yaml"
    yaml.write_text("stages\n")
    for name, value in (("stages", lambda: table), ("dvc_yaml", lambda: "stages\n"), ("dvc_yaml_path", lambda: yaml),
                        ("require_toolchain", lambda system_tools: None), ("git_dirty", lambda *a: []),
                        ("git_head", lambda: "head"), ("prepare", lambda: None)):
        monkeypatch.setattr(build, name, value)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    asked, ran = [], []

    def dvc(*args, check=True):
        asked.append(args)
        if args == ("status", "--json"):                       # at the start: only a is stale
            return _Done(0, json.dumps({"dvc.yaml:a": [{"changed deps": {"inputs/a": "modified"}}]}))
        if args[:2] == ("status", "--json"):                   # asked again: b unchanged, c changed on its own
            return _Done(0, json.dumps({"c": [{"changed deps": {"inputs/c": "modified"}}]} if args[2] == "c" else {}))
        return _Done(0, "")                                    # dvc commit

    monkeypatch.setattr(build, "dvc", dvc)
    monkeypatch.setattr(build, "subprocess", types.SimpleNamespace(
        STDOUT=-2, run=lambda argv, **kw: ran.append((argv[-1], kw["env"]["SFZMAPS_DVC_CHANGED_DEPS"])) or _Done(0, "")))
    assert build.build(None, 1, dry_run=False, force=False) == 0
    # b is asked again once a is recorded, and not run; c is asked once b counts as done, and runs with its own
    # changed deps from the second status
    assert asked == [("status", "--json"), ("commit", "--force", "a"), ("status", "--json", "b"),
                     ("status", "--json", "c"), ("commit", "--force", "c")]
    assert ran == [("a", '["inputs/a"]'), ("c", '["inputs/c"]')]
    out = capsys.readouterr().out
    assert "b, c only if still stale" in out and "up to date after its upstreams: b" in out


def _stage_env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    sj = tmp_path / "work" / "1964" / "s1" / "score.json"
    sj.parent.mkdir(parents=True)
    sj.write_text(json.dumps({"reason": "holdout_median"}))
    return sj


def test_stage_runs_its_commands_at_zero_dollars(tmp_path, monkeypatch):
    _stage_env(tmp_path, monkeypatch)
    got = []
    build.run_stage("edition-1964", run=lambda argv, env: (got.append((argv, env["SFZMAPS_MAX_USD"])) or (0, "")))
    assert [a for a, _ in got] == build.stage_commands("edition-1964") and {u for _, u in got} == {"0"}


def test_stage_fails_while_any_sheet_is_in_error_even_on_a_retry(tmp_path, monkeypatch):
    sj = _stage_env(tmp_path, monkeypatch)

    def run(argv, env):
        if argv[0] == "run":
            sj.write_text(json.dumps({"reason": "error: MemoryError"}))
        return 0, ""

    with pytest.raises(build.StageFailed, match="1964/s1"):
        build.run_stage("edition-1964", run=run)


def test_stage_fails_when_paper_skips_or_a_paid_read_is_needed(tmp_path, monkeypatch, on_the_per_sheet_warp):
    _stage_env(tmp_path, monkeypatch)
    with pytest.raises(build.StageFailed, match="skipped"):
        build.run_stage("edition-1964", run=lambda a, e: (0, "1964: skipped (no warped sheets)\n")
                        if a[0] == "paper" else (0, ""))
    with pytest.raises(build.StageFailed) as e:
        build.run_stage("edition-1964", run=lambda a, e: (build.PAID_READ_EXIT, "") if a[0] == "districts" else (0, ""))
    assert e.value.paid_read and "SFZMAPS_MAX_USD" in str(e.value)


def test_zero_dollar_cap_refuses_a_live_call_after_the_cache(monkeypatch):
    import numpy as np
    from pydantic import BaseModel

    from sfzmaps import llm

    class A(BaseModel):
        x: int

    class Client:
        def call(self, *a):
            raise AssertionError("no live call at $0")

    monkeypatch.setenv("SFZMAPS_MAX_USD", "0")
    with pytest.raises(llm.LLMQuotaError):
        llm.ask_json(np.zeros((4, 4, 3), np.uint8), "p", A, client=Client())


def test_one_build_at_a_time(tmp_path):
    with build.build_lock(tmp_path / "l"):
        with pytest.raises(SystemExit, match="another build"):
            with build.build_lock(tmp_path / "l"):
                pass


def test_build_cli_lists_stages_and_checks_dvc_yaml(monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps.cli import app
    r = CliRunner().invoke(app, ["build", "--list"])
    assert r.exit_code == 0 and "period-1980-1990" in r.output and "shared" in r.output
    r = CliRunner().invoke(app, ["build", "--force"])
    assert r.exit_code != 0
    monkeypatch.setattr(build, "dvc_yaml", lambda: "different\n")
    r = CliRunner().invoke(app, ["build", "--dry-run"])
    assert r.exit_code != 0 and "dvc.yaml is out of date" in str(r.exception or r.output)


def test_paid_read_exit_codes_agree():
    from sfzmaps import cli
    assert build.PAID_READ_EXIT == cli.PAID_READ_EXIT != 2      # 2 is click's usage error


def test_a_failed_record_is_reported_not_raised():
    def commit(n):
        if n == "a":
            raise RuntimeError("dvc commit: lock")
    res = build.run_build(["a", "b"], _table(), 2, run_stage=lambda n: None, commit=commit)
    assert "recording it failed" in res.failed["a"] and set(res.ran) == {"a", "b"} and not res.ok


def _saved_reads(tmp_path, images: dict[str, bytes], listed: dict[str, bytes]):
    """an images folder holding `images`, and a manifest naming `listed` (name -> the bytes it expects)"""
    import hashlib
    d = tmp_path / "images"
    for name, b in images.items():
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(b)
    m = tmp_path / "images.manifest.tsv"
    m.write_text("image\tsha256\tbytes\n" + "".join(
        f"{n}\t{hashlib.sha256(b).hexdigest()}\t{len(b)}\n" for n, b in listed.items()))
    return m, d


def test_saved_reads_stage_is_frozen_owns_the_images_and_nothing_depends_on_it():
    table = build.stages()
    st = table["saved-reads"]
    assert st.frozen and build.stage_outs(st) == ["data/saved-reads/images"]
    assert build.stage_deps(st) == ["saved-reads/images.manifest.tsv"]
    assert not any("saved-reads" in other.upstream for other in table.values())
    assert "src/sfzmaps/savedreads.py" not in build._code_deps()     # changing it restales no other stage


def test_saved_reads_check_names_missing_changed_and_unlisted_images(tmp_path):
    from sfzmaps import savedreads
    m, d = _saved_reads(tmp_path, {"a/1.png": b"one", "a/2.png": b"two!", "b/x.png": b"extra"},
                        {"a/1.png": b"one", "a/2.png": b"two", "a/3.png": b"three"})
    assert sorted(savedreads.check(m, d)) == ["differs from the manifest: a/2.png", "missing: a/3.png",
                                               "not in the manifest: b/x.png"]
    m, d = _saved_reads(tmp_path / "ok", {"a/1.png": b"one"}, {"a/1.png": b"one"})
    assert savedreads.check(m, d) == []


def test_saved_reads_stage_fails_unless_the_images_match(tmp_path, monkeypatch):
    from sfzmaps import savedreads
    m, d = _saved_reads(tmp_path, {"a/1.png": b"one"}, {"a/1.png": b"uno"})
    monkeypatch.setattr(savedreads, "manifest_path", lambda: m)
    monkeypatch.setattr(savedreads, "images_dir", lambda: d)
    with pytest.raises(build.StageFailed, match="differs from the manifest: a/1.png"):
        build.run_stage("saved-reads", run=lambda argv, env: pytest.fail("runs no sfzmaps command"))
    (d / "a/1.png").write_bytes(b"uno")
    build.run_stage("saved-reads", run=lambda argv, env: pytest.fail("runs no sfzmaps command"))


def test_every_series_has_one_warp_stage_after_the_stage_that_places_it():
    table = build.stages()
    names = list(table)
    warps = {n: st for n, st in table.items() if st.warp}
    # a series placed by the stitch has its placement's stage under the same name instead
    assert sorted([*(st.warp for st in warps.values()), *switch.SWITCHED]) == sorted(SERIES)
    for n, st in warps.items():
        assert n == f"warp-{st.warp}" and not st.series and not st.districts and not st.frozen
        owner = [o for o, ost in table.items() if st.warp in ost.series]
        assert len(owner) == 1 and st.upstream == (owner[0], "refdata")
        assert names.index(n) > names.index(owner[0]) and names.index(n) < names.index("shared")
    for s in switch.SWITCHED:
        st = table[f"warp-{s}"]
        assert st.command == ("place", "series", s) and not st.warp and not st.frozen
        assert names.index(st.name) > names.index("place-reference") and names.index(st.name) < names.index("shared")


def test_a_warp_stage_reads_its_series_work_and_writes_data_warp(on_the_per_sheet_warp):
    st = build.stages()["warp-1964"]
    assert build.stage_commands("warp-1964") == [["warp", "1964"]]
    assert build.stage_deps(st) == build._code_deps() + [
        "pyproject.toml", "uv.lock", "../pixi.toml", "../pixi.lock", "data/ref", "data/work/1964"]
    assert build.stage_outs(st) == ["data/warp/1964"]


def test_the_old_pipeline_stages_are_frozen():
    table = build.stages()
    old = [n for n in table if n.startswith(("edition-", "period-")) or n in ("today", "shared")]
    assert old and all(table[n].frozen for n in old)
    assert not any(st.frozen for n, st in table.items() if n.startswith("warp-"))


def test_a_build_prepares_only_for_the_old_stages():
    t = build.stages()
    assert build.needs_prepare(["warp-1964"], t) is False
    assert build.needs_prepare(["warp-1964", "today"], t) is True


def _command_stage():
    return build.Stage("x", (), (), command=("solver", "page"), reads=("data/warp/2000-digital-zoning",),
                       writes=("data/solver/page",), code=("sfzmaps.solver.paths",))


def test_a_command_stage_depends_on_its_import_closure_and_reads(monkeypatch):
    st = _command_stage()
    deps = build.stage_deps(st)
    for d in ("src/sfzmaps/solver/paths.py", "src/sfzmaps/config.py", "pyproject.toml", "uv.lock",
              "data/warp/2000-digital-zoning"):
        assert d in deps
    assert not any(d.startswith("src/sfzmaps/districts") or d.endswith("sheetwarp/probabilistic.py")
                   for d in deps)
    assert not any(d.endswith("build.py") for d in deps)
    assert build.stage_outs(st) == ["data/solver/page"]
    monkeypatch.setattr(build, "stages", lambda: {"x": st})
    assert build.stage_commands("x") == [["solver", "page"]]


def test_the_gpus_turns_are_in_no_command_stages_code_deps():
    from sfzmaps import fresh
    # the detector's stage imports sfzmaps.gpu (its training takes a turn on the GPU) ...
    assert any(p.name == "gpu.py" for p in fresh.code_files(["sfzmaps.solver.textnet.stage"]))
    # ... but the turns decide when it computes, never what: an edit to gpu.py reruns no stage
    for name, st in build.stages().items():
        if st.command:
            assert "sfzmaps.gpu" in st.cut and "src/sfzmaps/gpu.py" not in build.stage_deps(st), name
    # a stage that cuts nothing has it
    st = build.Stage("x", (), (), command=("solver", "text"), code=("sfzmaps.solver.textnet.stage",), cut=())
    assert "src/sfzmaps/gpu.py" in build.stage_deps(st)


def test_the_solver_packages_hold_no_module_list():
    # every solver stage imports both packages: an edit to their docstrings would rerun all of them (the detector's
    # training too), so they are one line each and the module list is in the README
    from sfzmaps import config
    for init in ("solver/__init__.py", "solver/textnet/__init__.py"):
        text = (config.PIPELINE_DIR / "src" / "sfzmaps" / init).read_text()
        assert len(text.splitlines()) == 1 and text.startswith('"""'), init


def test_the_page_and_the_lots_read_only_the_inputs_file_they_use():
    from sfzmaps.solver import paths, table
    t = build.stages()
    for name, used in (("solver-page", f"{paths.CUTS_FILE.parent.name}/{paths.CUTS_FILE.name}"),
                       ("solver-lots", f"{paths.TABLE_DIR.name}/{table.TABLE_FILE}")):
        inputs = [d for d in build.stage_deps(t[name]) if d.startswith("inputs/")]
        # a README, PROVENANCE.md or the table's by-eye corrections (read only in scoring) rerun nothing
        assert inputs == [f"inputs/{used}"], name


def test_the_walls_read_what_build_walls_reads_and_follow_the_one_detector():
    t = build.stages()
    st = t["solver-walls"]
    assert build.stage_commands("solver-walls") == [["solver", "walls"]]
    assert set(st.upstream) == {"solver-labels", "solver-text"}
    deps = build.stage_deps(st)
    for d in ("data/solver/page", "data/solver/lots", "data/solver/labels/strokes.npz",
              "data/solver/prints/terra_boxes.json", "data/solver/text/chance",
              "data/work/2000-digital-zoning",                  # the sheets' pages, where the text chance is read
              "data/warp/2000-digital-zoning", "src/sfzmaps/solver/walls.py", "src/sfzmaps/solver/wallevidence.py",
              "src/sfzmaps/solver/textgrid.py"):
        assert d in deps, d
    assert [d for d in deps if d.startswith("inputs/")] == ["inputs/merged-page/2000-digital-zoning.json"]
    # the held-out detectors' chance is an experiment's (`walls --chance held-out`), never the stage's
    assert "solver-text-reader" not in st.upstream and not any("text-reader" in d for d in deps)
    # not the prints' table, the detector's weights or scores, the rest of the labels, or the solve's code; of the
    # detector's code only what reads its chance (no training, no scoring)
    assert [d for d in deps if d.startswith("data/solver/text")] == ["data/solver/text/chance"]
    assert not any(d.endswith(("textnet/stage.py", "textnet/train.py", "textnet/predict.py", "textnet/model.py",
                               "textnet/scores.py", "textnet/score_stage.py", "textnet/trial.py",
                               "textnet/data.py", "textnet/model.py")) for d in deps)
    assert [d for d in deps if "/textnet/" in d] == ["src/sfzmaps/solver/textnet/boxes.py"]
    assert not any(d in ("data/solver/prints", "data/solver/prints/prints.parquet", "data/solver/labels")
                   or d.endswith(("solver/solve.py", "solver/placement.py", "solver/search.py")) for d in deps)
    assert build.stage_outs(st) == ["data/solver/walls"]


def test_placement_files_are_declared_for_the_placed_pages_of_a_switched_series_and_every_page_of_another(
        tmp_path, monkeypatch):
    from sfzmaps.place import switch
    from sfzmaps.solver import paths
    # S is placed by the stitch: z a zoning page, h a height page, d a duplicate scan of z; U keeps the per-sheet warp.
    # The table reads the tree's own page tables (pipeline/inputs), whatever the inputs folder is set to
    monkeypatch.setattr(config, "PIPELINE_DIR", tmp_path)
    (tmp_path / "inputs" / "S").mkdir(parents=True)
    (tmp_path / "inputs" / "page_kinds.csv").write_text("series,sheet,kind,map_type\nS,z,map,zoning\nS,h,map,height\n"
                                                        "S,d,map,zoning\nU,a,map,height\n")
    (tmp_path / "inputs" / "S" / "duplicate_scans.csv").write_text("sheet,kept,reason\nd,z,test\n")
    monkeypatch.setattr(switch, "SWITCHED", frozenset({"S"}))
    monkeypatch.setattr(paths, "TEXT_SHEETS", {"S": ("z", "h", "d"), "U": ("a", "b")})
    assert build._text_placement_files(("S", "U"), ("transform.json", "correction.npz")) == (
        "data/warp/S/z/transform.json", "data/warp/S/z/correction.npz",
        "data/warp/U/a/transform.json", "data/warp/U/a/correction.npz",
        "data/warp/U/b/transform.json", "data/warp/U/b/correction.npz")


def test_reader_stage_deps():
    from sfzmaps import fresh
    from sfzmaps.place import placed
    from sfzmaps.solver import paths
    from sfzmaps.solver.codereader import labels
    t = build.stages()
    st = t["solver-text-reader"]
    assert build.stage_commands("solver-text-reader") == [["solver", "text-reader"]]
    assert build.stage_outs(st) == ["data/solver/text-reader"]
    # after the lots, the prints and the training maps' warps
    assert set(st.upstream) == {"solver-lots", "solver-prints", *(f"warp-{s}" for s in paths.TEXT_TRAIN_SERIES)}
    names = list(t)
    assert all(names.index(u) < names.index("solver-text-reader") for u in st.upstream)
    deps = build.stage_deps(st)
    # its code deps are its import closure, without the GPU's turns and the folder swap
    code = [d for d in deps if d.startswith("src/")]
    closure = fresh.code_files(["sfzmaps.solver.textnet.reader_stage"], cut=frozenset(st.cut))
    assert code == sorted(p.relative_to(config.PIPELINE_DIR).as_posix() for p in closure)
    for f in ("textnet/reader_stage.py", "textnet/data.py", "textnet/train.py", "textnet/predict.py",
              "textnet/model.py", "textnet/stage.py", "codereader/labels.py", "grid.py", "paths.py"):
        assert f"src/sfzmaps/solver/{f}" in code, f
    assert "src/sfzmaps/transform.py" in code                   # it reads the placements
    assert not any(d.endswith(("/gpu.py", "solver/runs.py", "textnet/trial.py", "textnet/score_stage.py"))
                   for d in code)
    # of each training sheet its page, Sol's points and, when it is placed, its placement; Terra's boxes and the other
    # passes; the prints, the lots and the owner's answers, for the answered blocks
    rest = [d for d in deps if not d.startswith("src/")]
    placed_pages = 0
    for s in paths.TEXT_TRAIN_SERIES:
        here = placed.placed_sheets(s, paths.TEXT_SHEETS[s], config.PIPELINE_DIR / "inputs")
        placed_pages += len(here)
        for sheet in paths.TEXT_SHEETS[s]:
            for f in (f"data/work/{s}/{sheet}/page.png", f"data/work/{s}/{sheet}/district_labels.json"):
                assert f in rest, f
            for f in (f"data/warp/{s}/{sheet}/transform.json", f"data/warp/{s}/{sheet}/correction.npz"):
                assert (f in rest) == (sheet in here), f
    for f in ("saved-reads/answers/text-on-every-sheet.jsonl.gz", "saved-reads/answers/experiments-2000/text-positions",
              "data/solver/prints/prints.parquet", "data/solver/prints/terra_boxes.json", "data/solver/lots/lots.npz",
              "data/solver/lots/table.parquet", f"inputs/{labels.CODE_CHECK}/{labels.CASES_FILE}",
              f"inputs/{labels.CODE_CHECK}/{labels.ANSWERS_FILE}", "pyproject.toml", "uv.lock"):
        assert f in rest, f
    assert len(rest) == 2 + 2 * sum(len(paths.TEXT_SHEETS[s]) for s in paths.TEXT_TRAIN_SERIES) + 2 * placed_pages + 8
    # nothing of the walls' detector: the reader's detectors are their own
    assert not any(d.startswith("data/solver/text/") or d == "data/solver/text" for d in rest)


def test_text_reader_stages_deps():
    from sfzmaps import fresh
    from sfzmaps.solver import paths
    t = build.stages()
    names = list(t)
    maps = ("2000-digital-zoning", "1980-1990-zoning", "1990-1996-zoning")
    crops, train, read = t["solver-text-crops"], t["solver-text-train"], t["solver-text-read"]
    assert build.stage_commands("solver-text-crops") == [["solver", "text-crops"]]
    assert build.stage_commands("solver-text-train") == [["solver", "text-train"]]
    assert build.stage_commands("solver-text-read") == [["solver", "text-read"]]
    assert set(crops.upstream) == {"solver-lots", "solver-prints", "solver-text-reader", *(f"warp-{s}" for s in maps)}
    assert train.upstream == ("solver-text-crops",)
    assert set(read.upstream) == {"solver-text-crops", "solver-text-train", "solver-boxes"}
    for st in (crops, train, read):
        assert all(names.index(u) < names.index(st.name) for u in st.upstream)
        code = [d for d in build.stage_deps(st) if d.startswith("src/")]
        closure = fresh.code_files(list(st.code), cut=frozenset(st.cut))
        assert code == sorted(p.relative_to(config.PIPELINE_DIR).as_posix() for p in closure)
        assert not any(d.endswith(("/gpu.py", "solver/runs.py")) for d in code)
    # the training reads its crops alone, and only the text reader's training code can retrain it (GPU hours): not
    # the reading maths (ctc.py), which the reading stage alone imports
    assert [d for d in build.stage_deps(train) if not d.startswith("src/")] == ["pyproject.toml", "uv.lock",
                                                                                "data/solver/text-crops"]
    assert [d for d in build.stage_deps(train) if d.startswith("src/sfzmaps/solver/")] == [
        "src/sfzmaps/solver/__init__.py", "src/sfzmaps/solver/paths.py", "src/sfzmaps/solver/textread/__init__.py",
        "src/sfzmaps/solver/textread/model.py", "src/sfzmaps/solver/textread/store.py",
        "src/sfzmaps/solver/textread/train.py"]
    assert "src/sfzmaps/solver/textread/ctc.py" in build.stage_deps(read)
    # the inputs: each scan's pages, Sol's points and placements, Terra's boxes and the other passes, the prints, the
    # lots, the owner's answers and the code reader's detectors' held-out blocks and radius
    rest = [d for d in build.stage_deps(crops) if not d.startswith("src/")]
    for s in maps:
        for sheet in paths.TEXT_SHEETS[s]:
            for f in (f"data/work/{s}/{sheet}/page.png", f"data/work/{s}/{sheet}/district_labels.json",
                      f"data/warp/{s}/{sheet}/transform.json", f"data/warp/{s}/{sheet}/correction.npz"):
                assert f in rest, f
    for f in ("data/solver/text-reader/held.json", "data/solver/prints/prints.parquet", "data/solver/lots/lots.npz"):
        assert f in rest, f
    assert not any(d.startswith("data/solver/text/") for d in rest)
    # the reading: the crops' scoring files, the networks, the boxes and the 2000 pages
    rest = [d for d in build.stage_deps(read) if not d.startswith("src/")]
    assert "data/solver/text-train" in rest and "data/solver/boxes/boxes.parquet" in rest
    assert all(f"data/work/{paths.SERIES}/{sheet}/page.png" in rest for sheet in paths.SHEETS)
    assert not any(d.startswith("data/solver/text-crops/synth") for d in rest)
    assert [build.stage_outs(st) for st in (crops, train, read)] == [["data/solver/text-crops"],
                                                                     ["data/solver/text-train"],
                                                                     ["data/solver/text-read"]]


def test_the_solve_reads_what_the_solve_and_its_report_read():
    t = build.stages()
    st = t["solver-solve"]
    assert build.stage_commands("solver-solve") == [["solver", "solve", "final"]]
    assert "solver-walls" in st.upstream
    deps = build.stage_deps(st)
    for d in ("data/solver/lots", "data/solver/page/ink.png", "data/solver/prints/prints.parquet",
              "data/solver/labels", "data/solver/walls", "data/warp/2000-digital-zoning",
              "src/sfzmaps/solver/solve.py", "src/sfzmaps/solver/placement.py", "src/sfzmaps/solver/holes.py",
              "src/sfzmaps/solver/measures.py", "src/sfzmaps/solver/report.py"):
        assert d in deps, d
    # the hand leader moves and the by-eye corrections the score counts against; not the table file (the lots'
    # table.parquet carries it) or a README
    assert [d for d in deps if d.startswith("inputs/")] == ["inputs/hand-labels-2000/label_fixes.csv",
                                                            "inputs/zoning-2000/table-corrections.csv"]
    # the walls' and the detector's code reach the solve only through the walls they wrote
    assert not any(d.endswith(("solver/walls.py", "solver/wallevidence.py", "solver/textgrid.py"))
                   or "/textnet/" in d or d.startswith(("data/solver/text-", "data/work/")) for d in deps)
    assert build.stage_outs(st) == ["data/solver/solve"]


def test_the_2000_map_is_published_after_the_solve_by_its_own_stage():
    from sfzmaps.districts import solved
    t = build.stages()
    st = t["solver-publish"]
    assert build.stage_commands("solver-publish") == [["solver", "publish"]]
    assert {"solver-solve", "period-2000-digital"} <= set(st.upstream)
    deps = build.stage_deps(st)
    # the solver's files a publish reads, as the stage names them
    assert [p.relative_to(config.PIPELINE_DIR).as_posix() for p in solved.inputs()] == [
        d for d in deps if d.startswith("data/solver/")]
    for d in ("data/work/2000-digital-zoning/districts_raw.parquet",
              "data/out/2000-digital-zoning/districts/height.parquet", "inputs/2000-digital-zoning/overrides.csv",
              "src/sfzmaps/districts/solved.py", "src/sfzmaps/districts/assemble.py", "src/sfzmaps/solver/codes.py"):
        assert d in deps, d
    assert build.stage_outs(st) == [f"data/out/2000-digital-zoning/districts/{n}" for n in solved.PUBLISHED]
    # the period's stage keeps its sheets, tiles and heights, and leaves the published files to it
    period = build.stage_outs(t["period-2000-digital"])
    assert "data/work/2000-digital-zoning" in period and "data/out/2000-digital-zoning" not in period
    assert "data/out/2000-digital-zoning/districts/height.parquet" in period
    assert "data/out/2000-digital-height" in period
    assert "data/out/2000-digital-zoning/districts" in build.stage_deps(t["shared"])


def _overlaps(a: str, b: str) -> bool:
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def test_no_two_stages_write_one_path_and_no_stage_reads_its_own_downstream():
    _assert_dvc_accepts(build.stages())


def _assert_dvc_accepts(t):
    """What DVC refuses: one path written by two stages, and a cycle (a stage reading what its own outputs feed)."""
    outs = {n: build.stage_outs(st) for n, st in t.items()}
    names = list(t)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not any(_overlaps(x, y) for x in outs[a] for y in outs[b]), (a, b)
    reads = {n: [d for d in build.stage_deps(st) if d.startswith("data/")] for n, st in t.items()}
    after = {n: {m for m in names if m != n and any(_overlaps(d, o) for d in reads[m] for o in outs[n])}
             for n in names}
    for n in names:                                       # nothing downstream of a stage feeds it
        seen, todo = set(), list(after[n])
        while todo:
            m = todo.pop()
            if m not in seen:
                seen.add(m)
                todo.extend(after[m])
        assert n not in seen, n


def _with_a_solve(series, monkeypatch):
    """The stage table once `series` is in districts.solved.SOLVED, with a stand-in for its solver's stages (writing
    its root's lots and solve after its warp), as stages() makes it."""
    from sfzmaps.districts import solved
    t = build.stages()
    owner = {s: n for n, st in t.items() for s in st.series}
    monkeypatch.setattr(solved, "SOLVED", solved.SOLVED | {series})
    st = build.publish_stage(series, t, owner)
    shared = t.pop("shared")
    t[st.name] = st
    t["shared"] = build.Stage("shared", (), (), (*shared.upstream, st.name), frozen=True)
    return t


@pytest.mark.parametrize("series, owner, height", [("1964", "edition-1964", None),
                                                   ("1990-1996-zoning", "period-1990-1996", "1990-1996-height")])
def test_a_series_published_from_its_solve_gets_its_own_stage_and_its_edition_hands_over(series, owner, height,
                                                                                         monkeypatch,
                                                                                         on_the_per_sheet_warp):
    t = _with_a_solve(series, monkeypatch)
    st = t[f"solver-publish-{series}"]
    assert st.command == ("solver", "publish", "--series", series)
    assert st.upstream == ("refdata", owner, f"solver-lots-{series}", f"solver-solve-{series}")
    deps = build.stage_deps(st)
    root = f"data/solver/{series}"
    assert [d for d in deps if d.startswith("data/solver/")] == [
        f"{root}/solve/runs/final.npz", f"{root}/solve/report.json", f"{root}/lots/table.parquet",
        f"{root}/lots/lots.npz"]
    for d in (f"data/work/{series}/districts_raw.parquet", f"inputs/{series}", "inputs/parks.csv",
              "data/ref/parcels.parquet", "../docs/research/zoning-districts.csv", "src/sfzmaps/districts/solved.py"):
        assert d in deps, d
    assert (f"data/out/{series}/districts/height.parquet" in deps) == bool(height)
    assert (f"inputs/{height}" in deps) if height else not any(d.endswith("-height") for d in deps)
    assert build.stage_outs(st) == [f"data/out/{series}/districts/{n}" for n in
                                    ("parcels.fgb", "districts.fgb", "stats.json", "stats.json.inputs.json",
                                     "unknown_codes.json")]
    # its edition or period keeps its sheets, tiles and heights, and hands it the published files
    outs = build.stage_outs(t[owner])
    assert f"data/work/{series}" in outs and f"data/out/{series}" not in outs
    assert f"data/out/{series}/{series}.pmtiles" in outs and f"data/out/{series}/review.html" in outs
    assert (f"data/out/{series}/districts/height.parquet" in outs) == bool(height)
    assert not any(o.startswith(f"data/out/{series}/districts/") and "height" not in o for o in outs)
    assert st.name in t["shared"].upstream
    _assert_dvc_accepts(t)


def test_a_series_in_solved_before_its_solver_has_stages_stops_the_stage_table(monkeypatch, on_the_per_sheet_warp):
    from sfzmaps.districts import solved
    from sfzmaps.solver import paths
    monkeypatch.setattr(solved, "SOLVED", solved.SOLVED | {"1964"})
    monkeypatch.setattr(paths, "ALL_YEARS", tuple(s for s in paths.ALL_YEARS if s != "1964"))
    with pytest.raises(ValueError, match="1964 is in districts.solved.SOLVED but no stage writes data/solver/1964/"):
        build.stages()


def test_needs_prepare_is_false_for_command_stages():
    st = _command_stage()
    assert build.needs_prepare(["x"], {"x": st}) is False


@pytest.mark.parametrize("build_jobs, workers", [(1, 6), (2, 3), (4, 1), (8, 1)])
def test_the_warp_stages_a_build_runs_at_once_share_one_budget_of_workers(monkeypatch, build_jobs, workers,
                                                                          on_the_per_sheet_warp):
    monkeypatch.setenv(build.BUILD_JOBS_ENV, str(build_jobs))
    monkeypatch.setattr(build, "WARP_WORKERS", 6)
    got = []
    build.run_stage("warp-1964", run=lambda argv, env: got.append(argv) or (0, ""))
    assert got == [["warp", "1964", "--jobs", str(workers)]]


# --- the placement's stages (a series placed by the stitch: place.switch.SWITCHED) -----------------------------

NEW = {"frame-model", "find-model", "frame", "streets-1921", "streets-2000-digital-zoning", "place-reference",
       "publish-1921"}
TILE_FILES = ("1921.pmtiles", "1921.inputs.json", "1921-paper.pmtiles", "1921-paper.inputs.json",
              "changes.wgs84.geojson", "manifest.json", "review.html")


def _blocks(yaml: str) -> dict[str, str]:
    """dvc.yaml's text per stage, in order"""
    out, name = {}, None
    for line in yaml.splitlines(keepends=True):
        if line.startswith("  ") and not line.startswith("   "):
            name = line.strip().rstrip(":")
            out[name] = ""
        if name:
            out[name] += line
    return out


def test_with_nothing_switched_the_stage_table_is_todays(monkeypatch):           # design §20 test 8
    monkeypatch.setattr(switch, "SWITCHED", frozenset())
    t = build.stages()
    assert not NEW & set(t)
    assert t["warp-1921"] == build.Stage("warp-1921", (), (), ("edition-1921", "refdata"), warp="1921")
    assert not any(st.alone for st in t.values())


def test_every_other_switched_warp_reads_the_crossings_frame_cuts_and_pages_of_the_series_that_sets_the_resolution():
    # place.switch.WHOLE_FT_SERIES: its rough starts give every other switched series' whole its resolution
    t, ref = build.stages(), switch.WHOLE_FT_SERIES
    own = t[f"warp-{ref}"]
    assert own.upstream[1:] == ("refdata", "frame", f"streets-{ref}", "place-reference")
    assert own.reads.count(f"data/streets/{ref}") == 1
    for s in sorted(switch.SWITCHED - {ref}):
        st = t[f"warp-{s}"]
        assert st.upstream[1:] == ("refdata", "frame", f"streets-{s}", "place-reference", f"streets-{ref}",
                                   own.upstream[0])
        assert {f"data/streets/{ref}", f"data/frame/{ref}", f"data/work/{ref}",
                f"inputs/{ref}/duplicate_scans.csv"} <= set(st.reads)  # its pages: each frame cut is checked by them
        assert f"data/streets/{ref}" in build.stage_deps(st)


def test_switching_1921_adds_the_new_stages_and_changes_only_warp_1921(monkeypatch):
    monkeypatch.setattr(switch, "SWITCHED", frozenset({"1921"}))
    on, on_yaml = build.stages(), build.dvc_yaml()
    monkeypatch.setattr(switch, "SWITCHED", frozenset())
    off, off_yaml = build.stages(), build.dvc_yaml()
    assert set(on) - set(off) == NEW and set(off) <= set(on)
    changed = {"warp-1921", "edition-1921", "shared"}
    for n in off:
        if n not in changed:
            assert (build.stage_deps(on[n]), build.stage_outs(on[n]), build.stage_commands_of(on[n])) == \
                   (build.stage_deps(off[n]), build.stage_outs(off[n]), build.stage_commands_of(off[n])), n
    assert on["warp-1921"].command == ("place", "series", "1921")
    # the edition keeps its deps and hands its published files to publish-1921; shared waits for that stage too
    assert build.stage_deps(on["edition-1921"]) == build.stage_deps(off["edition-1921"])
    assert build.stage_outs(off["edition-1921"]) == ["data/work/1921", "data/out/1921"]
    assert build.stage_commands_of(off["edition-1921"]) == [["run", "--year", "1921"], ["paper", "--year", "1921"],
                                                            ["districts", "--series", "1921"]]
    assert on["shared"].upstream == (*off["shared"].upstream, "publish-1921")
    assert build.stage_deps(on["shared"]) == build.stage_deps(off["shared"])
    # dvc.yaml: every other stage's text unchanged byte for byte, in the same order (shared's upstream is not in it);
    # the new block, warp-1921 then publish-1921 last in it, comes after the per-sheet warps and before the solver's
    # stages
    a, b = _blocks(on_yaml), _blocks(off_yaml)
    assert all(a[n] == b[n] for n in b if n not in {"warp-1921", "edition-1921"})
    assert a["edition-1921"] != b["edition-1921"]
    assert [n for n in a if n not in NEW | {"warp-1921"}] == [n for n in b if n != "warp-1921"]
    names = list(a)
    block = names[names.index("frame-model"):names.index("publish-1921") + 1]
    assert block == ["frame-model", "find-model", "frame", "streets-1921", "streets-2000-digital-zoning",
                     "place-reference", "warp-1921", "publish-1921"]
    assert names.index("warp-2000-digital-su") < names.index("frame-model")
    assert names.index("publish-1921") < min(names.index(n) for n in names if n.startswith("solver-"))


def _pre_switch_code_deps() -> list[str]:
    """`build._code_deps` as it was before the tile layer read the switch (1f27533 to 089ff13), frozen."""
    src = config.PIPELINE_DIR / "src" / "sfzmaps"
    return [f"src/sfzmaps/{p.name}" for p in sorted(src.iterdir()) if p.name not in build.CODE_EXCLUDE]


def test_with_nothing_switched_dvc_yaml_differs_from_the_pre_switch_one_only_by_the_switch_line(monkeypatch):
    # The tile layer reads `place.switch` (where a series' sheets are), so every old-style stage (edition-*,
    # period-*, today, shared, each per-sheet warp-<S>) tracks place/switch.py, though the rest of `place` stays out of
    # their code.  What this guards: the old-style stages' code deps (`_code_deps`) against a frozen copy of them as
    # they were before the switch: with SWITCHED empty, each old-style stanza has exactly the one line
    # `- src/sfzmaps/place/switch.py` more, after its last code line, so a later addition to their code deps (a new
    # top-level module, a narrowed CODE_EXCLUDE) fails here.  The other stanzas (the command stages, refdata,
    # saved-reads) never read `_code_deps`, so their half compares the generator with itself and only checks that the
    # stanzas and their order line up; it cannot catch a change to them.  (Against the committed pre-plan dvc.yaml,
    # 1f27533, the command stages whose import closure holds the tile layer, solver-publish*, list place/__init__.py
    # and place/switch.py besides: their closure, tested below.)
    monkeypatch.setattr(switch, "SWITCHED", frozenset())
    now = _blocks(build.dvc_yaml())
    monkeypatch.setattr(build, "_code_deps", _pre_switch_code_deps)
    before = _blocks(build.dvc_yaml())
    assert list(now) == list(before)
    t = build.stages()
    old_style = {n for n, st in t.items() if not (st.command or st.refdata or st.recorded or st.saved_reads)}
    assert old_style == {n for n in t if n.startswith(("edition-", "period-", "warp-"))} | {"today", "shared"}
    assert {f"warp-{s}" for s in SERIES} <= old_style
    line = "      - src/sfzmaps/place/switch.py\n"
    for n in now:
        if n not in old_style:
            assert now[n] == before[n], n
            continue
        lines = before[n].splitlines(keepends=True)
        last = max(i for i, x in enumerate(lines) if x.startswith("      - src/sfzmaps/"))
        assert now[n] == "".join([*lines[:last + 1], line, *lines[last + 1:]]), n


def test_every_stage_that_runs_the_tile_layer_tracks_the_switch():
    # a change to SWITCHED moves where the tile layer reads a series' sheets: every stage listing stitch.py or
    # manifest.py lists the switch too (the old-style stages through `_code_deps`, the command stages through their
    # import closure)
    assert [d for d in build._code_deps() if d.startswith("src/sfzmaps/place/")] == ["src/sfzmaps/place/switch.py"]
    for n, st in build.stages().items():
        deps = build.stage_deps(st)
        if {"src/sfzmaps/stitch.py", "src/sfzmaps/manifest.py"} & set(deps):
            assert "src/sfzmaps/place/switch.py" in deps, n


def test_the_placement_stages_read_and_write_what_their_commands_do():
    t = build.stages()
    placed = switch.placed_series()
    assert "1921" in placed and "2000-digital-zoning" in placed
    fr = t["frame"]
    assert fr.command == ("frame", "--predict-only", *(a for s in placed for a in ("--series", s)))
    assert fr.upstream[0] == "frame-model" and set(fr.upstream[1:]) == {n for n, st in t.items() if st.series}
    assert {f"data/work/{s}" for s in SERIES} <= set(fr.reads)
    assert build.stage_outs(fr) == [*(f"data/frame/{s}" for s in placed), *(f"data/frame/features/{s}" for s in placed)]
    st = t["streets-1921"]
    assert st.command == ("place", "streets", "1921") and st.upstream == ("frame", "find-model", "edition-1921")
    assert st.reads == ("data/find/runs/all-pieces/model.pt", "data/work/1921", "data/frame/1921",
                        "inputs/page_kinds.csv", "inputs/1921/duplicate_scans.csv")
    assert build.stage_outs(st) == ["data/find/runs/all-pieces/sheets/1921", "data/streets/1921"]
    # 2000 has no duplicate scans file: nothing of its inputs folder is read
    assert not any(r.startswith("inputs/2000-digital-zoning") for r in t["streets-2000-digital-zoning"].reads)
    ref = t["place-reference"]
    assert ref.upstream == ("refdata", "streets-2000-digital-zoning", "warp-2000-digital-zoning", "period-2000-digital")
    assert build.stage_outs(ref) == ["data/placeref"]
    w = t["warp-1921"]
    assert w.upstream == ("edition-1921", "refdata", "frame", "streets-1921", "place-reference")
    for r in ("data/streets/1921", "data/frame/1921", "data/work/1921", "data/placeref", "inputs/districts.csv",
              "inputs/print_turns.csv", "inputs/sheet_anchors.csv",
              "inputs/1921/duplicate_scans.csv", "../pixi.lock"):
        assert r in w.reads, r
    assert not any(r.startswith("inputs/1921/") and r != "inputs/1921/duplicate_scans.csv" for r in w.reads)
    assert build.stage_outs(w) == ["data/warp/1921", "data/stitch/1921"]
    assert {n for n, s in t.items() if s.alone} == {"frame", *(f"streets-{s}" for s in placed),
                                                     *(f"warp-{s}" for s in switch.SWITCHED)}
    _assert_dvc_accepts(t)


def test_a_build_of_warp_1921_from_a_clean_state_runs_the_placement_and_the_2000_warp_it_is_measured_on():
    t = build.stages()
    # every stage stale (nothing recorded); the recorded models are frozen, recorded only by --force
    assert build.plan_run(set(t), ["warp-1921"], t) == [
        "warp-2000-digital-zoning", "frame", "streets-1921", "streets-2000-digital-zoning", "place-reference",
        "warp-1921"]
    assert build.plan_run(set(), ["frame-model", "find-model"], t, force=True) == ["frame-model", "find-model"]


def test_the_recorded_models_have_no_code_deps_and_refuse_a_missing_file(tmp_path, monkeypatch):
    from sfzmaps.frame import data as frame_data
    from sfzmaps.frame import run as frame_run
    from sfzmaps.place import streets
    t = build.stages()
    for name, outs in build.RECORDED.items():
        st = t[name]
        assert st.frozen and build.stage_deps(st) == [] and build.stage_outs(st) == list(outs)
        assert build.stage_commands(name) == [] and not build.needs_prepare([name], t)
    # what the commands read is what is recorded
    assert build.RECORDED["find-model"] == (f"data/find/runs/{streets.RUN}/model.pt",)
    assert build.RECORDED["frame-model"] == (f"data/frame/{frame_run.MODEL_DIR}",
                                             f"data/frame/{frame_run.REDUCER_FILE}")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(frame_data, "OUT", tmp_path / "frame")
    model = tmp_path / "frame" / "model"
    model.mkdir(parents=True)
    (model / "model.json").write_text(json.dumps({"head_seeds": [0, 1]}))
    for f in (model / "dev_logits.npz", model / "head-0.pt", tmp_path / "frame" / "reducer.npz"):
        f.write_bytes(b"x")
    def never(argv, env):
        pytest.fail("a recorded model runs no command")
    with pytest.raises(build.StageFailed, match="head-1.pt.*sfzmaps frame.*--force frame-model"):
        build.run_stage("frame-model", run=never)
    (model / "head-1.pt").write_bytes(b"x")
    build.run_stage("frame-model", run=never)
    assert all(str(f).startswith(str(tmp_path / "frame")) and (f.parent == model or f.name == "reducer.npz")
               for f in frame_run.model_files(tmp_path / "frame"))
    with pytest.raises(build.StageFailed, match="model.pt.*--force find-model"):
        build.run_stage("find-model", run=never)
    (tmp_path / "find" / "runs" / "all-pieces").mkdir(parents=True)
    (tmp_path / "find" / "runs" / "all-pieces" / "model.pt").write_bytes(b"x")
    build.run_stage("find-model", run=never)


def test_streets_and_reference_do_not_depend_on_the_stitch_or_the_warp():
    t = build.stages()
    for n in ("streets-1921", "streets-2000-digital-zoning"):
        deps = build.stage_deps(t[n])
        assert "src/sfzmaps/place/streets.py" in deps and "src/sfzmaps/place/crossings.py" in deps
        assert not any(p.endswith(("place/stitch.py", "place/whole.py", "sheetwarp/probabilistic.py")) for p in deps)
    deps = build.stage_deps(t["place-reference"])
    assert not any(p.endswith(("place/stitch.py", "place/whole.py", "place/stage.py", "place/streets.py"))
                   for p in deps)
    # the tile layer and the district readers never run in a placement stage (build.PLACEMENT_NOT_RUN)
    for n in ("streets-1921", "streets-2000-digital-zoning", "place-reference", "warp-1921"):
        deps = build.stage_deps(t[n])
        assert not {"src/sfzmaps/stitch.py", "src/sfzmaps/manifest.py", "src/sfzmaps/districts/sampling.py",
                    "src/sfzmaps/place/look.py", "src/sfzmaps/place/switch.py"} & set(deps)


def _not_run_problems(st: build.Stage) -> list:
    """Where, in what is left of a stage's import closure once its `cut` is left out, the code can reach a cut module
    or a gate (`build.NOT_RUN_GATES`): an import of a cut module, or any use of a name that resolves (through the
    module's imports, aliases included, and its own top-level functions) to a cut module or a gate, anywhere but
    inside a gate itself.  Empty: the cut modules never run in the stage."""
    import ast

    from sfzmaps import fresh
    cut = set(st.cut) - set(build.OUTPUT_NEUTRAL)
    gates = {f"{m}.{f}" for m, fs in build.NOT_RUN_GATES.items() for f in fs}
    src = fresh._PKG_DIR.parent
    problems = []
    for p in fresh.code_files(list(st.code), cut=frozenset(st.cut)):
        module = ".".join(p.relative_to(src).with_suffix("").parts).removesuffix(".__init__")
        tree = ast.parse(p.read_text())
        alias, tops = {}, {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for node in ast.walk(tree):                     # (the package has no relative imports)
            if isinstance(node, ast.Import):
                for a in node.names:
                    alias[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    alias[a.asname or a.name] = f"{node.module}.{a.name}"

        def qual(e):
            if isinstance(e, ast.Name):
                return alias.get(e.id) or (f"{module}.{e.id}" if e.id in tops else None)
            if isinstance(e, ast.Attribute):
                base = qual(e.value)
                return f"{base}.{e.attr}" if base else None
            return None

        def reaches(q):
            return q is not None and (q in gates or any(q == c or q.startswith(c + ".") for c in cut))

        def walk(node, scope):
            for ch in ast.iter_child_nodes(node):
                inner = (*scope, ch.name) if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) \
                    else scope
                in_gate = bool(scope) and f"{module}.{scope[0]}" in gates or \
                    not scope and f"{module}.{getattr(ch, 'name', '')}" in gates and isinstance(ch, ast.FunctionDef)
                if not in_gate:
                    if isinstance(ch, ast.Import):
                        problems.extend((module, scope, a.name) for a in ch.names if reaches(a.name))
                    elif isinstance(ch, ast.ImportFrom):
                        problems.extend((module, scope, q) for q in (ch.module, *(f"{ch.module}.{a.name}" for a in
                                                                                  ch.names)) if reaches(q))
                    elif isinstance(ch, (ast.Name, ast.Attribute)) and reaches(qual(ch)):
                        problems.append((module, scope, qual(ch)))
                if not in_gate:
                    walk(ch, inner)
        walk(tree, ())
    return problems


def test_what_the_placement_stages_leave_out_is_reached_only_through_functions_they_never_call():
    """Each placement stage's cut (`build.PLACEMENT_NOT_RUN`) is right only while what is left
    of its closure reaches the cut modules only inside the gates and never uses a gate."""
    import sfzmaps.districts.read
    for module, fs in build.NOT_RUN_GATES.items():           # the gates exist, as top-level functions
        for f in fs:
            assert callable(getattr(sys.modules[module], f)), (module, f)
    t = build.stages()
    for n in ("streets-1921", "streets-2000-digital-zoning", "place-reference", "warp-1921"):
        assert _not_run_problems(t[n]) == [], n


def test_the_guard_finds_a_gate_used_outside_the_gates_aliased_or_from_another_function(tmp_path, monkeypatch):
    """The guard above on a made-up stage: a non-gate function of districts.read calling `read_raw`, an aliased
    import of a gate, and a module-level import of a cut module are each found."""
    from sfzmaps import fresh
    pkg = tmp_path / "sfzmaps"
    (pkg / "districts").mkdir(parents=True)
    for f in ("__init__.py", "districts/__init__.py", "stitch.py"):
        (pkg / f).write_text("")
    (pkg / "districts" / "read.py").write_text(
        "def read_raw():\n    from sfzmaps import stitch\n    return stitch\n\n"
        "def helper():\n    return read_raw()\n")
    (pkg / "entry.py").write_text("from sfzmaps.districts.read import read_raw as r\nfrom sfzmaps import stitch\n")
    monkeypatch.setattr(fresh, "_PKG_DIR", pkg)
    got = _not_run_problems(build.Stage("x", (), (), command=("x",), code=("sfzmaps.entry",),
                                        cut=(*build.OUTPUT_NEUTRAL, "sfzmaps.stitch")))
    assert ("sfzmaps.districts.read", ("helper",), "sfzmaps.districts.read.read_raw") in got
    assert ("sfzmaps.entry", (), "sfzmaps.districts.read.read_raw") in got
    assert ("sfzmaps.entry", (), "sfzmaps.stitch") in got
    assert not any(m == "sfzmaps.districts.read" and s == ("read_raw",) for m, s, _ in got)


def test_a_stage_run_alone_has_no_other_stage_beside_it():
    S = build.Stage
    t = {"a": S("a", (), ()), "b": S("b", (), (), alone=True), "c": S("c", (), ()), "d": S("d", (), ()),
         "z": S("z", (), (), ("b",), alone=True)}
    live, spans, lock = set(), {}, threading.Lock()

    def run(n):
        with lock:
            spans[n] = set(live)               # what ran beside it when it started
            live.add(n)
        time.sleep(0.03)
        with lock:
            live.discard(n)
            for m in live:
                spans[m].add(n)                # ... and while it ran
    res = build.run_build(list(t), t, 4, run_stage=run, commit=lambda n: None)
    assert res.ok and sorted(res.ran) == sorted(t)
    assert not spans["b"] and not spans["z"]
    assert not any({"b", "z"} & spans[n] for n in "acd")
    assert spans["a"] or spans["c"] or spans["d"]      # the others still run side by side


def test_a_series_both_switched_and_published_from_its_solve_stops_the_stage_table(monkeypatch):
    from sfzmaps.districts import solved
    monkeypatch.setattr(solved, "SOLVED", solved.SOLVED | {"1921"})
    with pytest.raises(ValueError, match="1921 is both placed by the stitch"):
        build.stages()


def test_a_switched_series_stage_runs_its_placement_without_a_share_of_the_warp_workers(monkeypatch):
    monkeypatch.setenv(build.BUILD_JOBS_ENV, "2")
    got = []
    build.run_stage("warp-1921", run=lambda argv, env: got.append((argv, env["SFZMAPS_MAX_USD"])) or (0, ""))
    assert got == [(["place", "series", "1921"], "0")]


# --- publishing a switched series (design §5, `publish-<S>`) ------------------------------------------------------

def test_publish_1921_builds_the_tiles_from_data_warp_and_the_edition_keeps_its_reads():
    t = build.stages()
    assert t["publish-1921"].command == ("tiles", "--year", "1921", "--with-paper")
    assert build.stage_outs(t["edition-1921"]) == ["data/work/1921", "data/out/1921/districts"]
    # the edition: the old pipeline's sheets (what the district readers read) unpublished, no paper re-warp of the old
    # placement (nothing reads it once switched), the districts without the review page (publish-1921's)
    assert build.stage_commands("edition-1921") == [["run", "--year", "1921", "--no-publish"],
                                                    ["districts", "--series", "1921", "--no-review-page"]]


def test_publish_1921_reads_the_placement_and_the_sheets_records_and_writes_what_the_edition_left():
    t = build.stages()
    p = t["publish-1921"]
    assert p.upstream == ("warp-1921", "edition-1921", "refdata") and not (p.frozen or p.alone or p.series)
    # the placement's rasters and footprints; the old pipeline's sheet records (score.json: the draw order and status;
    # changes.geojson: the review page's overlay); the page types (which pages a zoning edition's layers hold); the
    # sheets' reviews (manifest's status); the districts folder (whether the review page links its pmtiles); the parcels
    # (the review page's blocks); the review page's template; the pinned GDAL tools
    assert p.reads == ("data/warp/1921", "data/work/1921", "inputs/page_kinds.csv", "inputs/1921/reviews", "data/out/1921/districts",
                       "data/ref/parcels.parquet", "src/sfzmaps/templates/review.html", "../pixi.toml", "../pixi.lock")
    # its code holds the order of the writes and the zooms (reviewpage.publish_series, stitch's MIN_ZOOM/MAX_ZOOM)
    assert "src/sfzmaps/reviewpage.py" in build.stage_deps(p) and "src/sfzmaps/stitch.py" in build.stage_deps(p)
    assert build.stage_outs(p) == [f"data/out/1921/{f}" for f in TILE_FILES]
    deps = build.stage_deps(p)
    for f in ("stitch.py", "manifest.py", "reviewpage.py", "tiles.py", "place/switch.py"):
        assert f"src/sfzmaps/{f}" in deps, f
    # no placement code runs in it: of place/, only the switch (where the sheets are)
    assert [d for d in deps if d.startswith("src/sfzmaps/place/")] == ["src/sfzmaps/place/__init__.py",
                                                                       "src/sfzmaps/place/switch.py"]
    # the edition keeps the sheets and the districts; together the two write what the edition wrote alone
    ed = build.stage_outs(t["edition-1921"])
    assert not any(_overlaps(a, b) for a in ed for b in build.stage_outs(p))
    assert "publish-1921" in t["shared"].upstream
    _assert_dvc_accepts(t)
    # from a clean state, a build of it runs the placement first (the edition and refdata are frozen)
    assert build.plan_run(set(t), ["publish-1921"], t) == [
        "warp-2000-digital-zoning", "frame", "streets-1921", "streets-2000-digital-zoning", "place-reference",
        "warp-1921", "publish-1921"]


def test_a_switched_series_publish_reads_the_page_types(tmp_path, monkeypatch):
    # the page types (inputs/page_kinds.csv) decide whether a page is in the layers (stitch.layer_sheets), so its publish
    # always reads them; the series' reviews only when the folder exists
    owner = {"1921": "edition-1921"}
    monkeypatch.setattr(config, "PIPELINE_DIR", tmp_path)
    assert [r for r in build.publish_tiles_stage("1921", owner).reads if r.startswith("inputs/")] == [
        "inputs/page_kinds.csv"]
    (tmp_path / "inputs" / "1921" / "reviews").mkdir(parents=True)
    assert [r for r in build.publish_tiles_stage("1921", owner).reads if r.startswith("inputs/")] == [
        "inputs/page_kinds.csv", "inputs/1921/reviews"]


def test_with_nothing_switched_no_stage_publishes_and_the_edition_publishes_as_before(monkeypatch):
    monkeypatch.setattr(switch, "SWITCHED", frozenset())
    t = build.stages()
    assert not any(n.startswith("publish-") for n in t)
    assert "publish-1921" not in build.dvc_yaml()
    assert build.stage_commands_of(t["edition-1921"]) == [["run", "--year", "1921"], ["paper", "--year", "1921"],
                                                          ["districts", "--series", "1921"]]


def test_a_switched_series_edition_runs_without_publishing_and_its_publish_runs_the_tiles_at_zero_dollars(
        tmp_path, monkeypatch):
    _stage_env(tmp_path, monkeypatch)
    got = []
    for name in ("edition-1921", "publish-1921"):
        build.run_stage(name, run=lambda argv, env: got.append((argv, env["SFZMAPS_MAX_USD"])) or (0, ""))
    assert got == [(["run", "--year", "1921", "--no-publish"], "0"),
                   (["districts", "--series", "1921", "--no-review-page"], "0"),
                   (["tiles", "--year", "1921", "--with-paper"], "0")]


def test_a_switched_zoning_series_in_a_period_hands_only_its_tiles_to_its_publish(monkeypatch):
    # a period's zoning series keeps the read of its heights in districts/ (the period's stage writes it): its publish
    # stage writes the tiles, manifest and review page only (the series taken out of SOLVED: switched and solved at
    # once is refused)
    from sfzmaps.districts import solved
    s = "1990-1996-zoning"
    monkeypatch.setattr(switch, "SWITCHED", frozenset({"1921", s}))
    monkeypatch.setattr(solved, "SOLVED", solved.SOLVED - {s})
    t = build.stages()
    assert build.stage_outs(t[f"publish-{s}"]) == [f"data/out/{s}/{f.replace('1921', s)}" for f in TILE_FILES]
    outs = build.stage_outs(t["period-1990-1996"])
    assert f"data/out/{s}/districts" in outs and f"data/out/{s}" not in outs
    # the heights' districts rewrite the zoning series' review page: both without it; the height series' own sheets
    # are published as before
    assert build.stage_commands_of(t["period-1990-1996"]) == [
        ["run", "--year", s, "--no-publish"], ["run", "--year", "1990-1996-height"], ["run", "--year", "1990-1996-su"],
        ["paper", "--year", "1990-1996-height"], ["paper", "--year", "1990-1996-su"],
        ["districts", "--series", "1990-1996-height", "--no-review-page"],
        ["districts", "--series", s, "--no-review-page"]]
    _assert_dvc_accepts(t)
