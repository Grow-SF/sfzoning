"""Build DAG (`sfzmaps.build`) and `pipeline/dvc.yaml` invariants:
- Single unified non-frozen DAG covering every series from raw fetch through `shared`.
- Zero overlapping stage outputs, zero cycles, every non-data dep exists in git.
- Parallel scheduler (`run_build`): `--jobs`, GPU / all-CPU resource slots, failure/skip, recheck.
"""
import json
import threading
import time

import pytest

from sfzmaps import build, config
from sfzmaps.districts import solved
from sfzmaps.districts.series import SERIES
from sfzmaps.zonereader import paths as zr_paths

TILE_FILES = ("1921.pmtiles", "1921.inputs.json", "1921-paper.pmtiles", "1921-paper.inputs.json",
              "changes.wgs84.geojson", "manifest.json", "review.html")


def _overlaps(a: str, b: str) -> bool:
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _assert_dvc_accepts(t: dict[str, build.Stage]):
    """What DVC refuses: one path written by two stages, and a cycle (a stage reading what its own outputs feed)."""
    outs = {n: build.stage_outs(st) for n, st in t.items()}
    names = list(t)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not any(_overlaps(x, y) for x in outs[a] for y in outs[b]), (a, b)
    reads = {n: build.stage_deps(st) for n, st in t.items()}
    after = {n: {m for m in names if m != n and any(_overlaps(d, o) for d in reads[m] for o in outs[n])}
             for n in names}
    for n in names:
        seen, todo = set(), list(after[n])
        while todo:
            m = todo.pop()
            if m not in seen:
                seen.add(m)
                todo.extend(after[m])
        assert n not in seen, f"cycle involving {n}"


def test_committed_dvc_yaml_is_the_generated_one():
    assert build.dvc_yaml_path().read_text() == build.dvc_yaml(), \
        "run `uv run sfzmaps build --write-dvc-yaml`"


def test_dvc_yaml_is_the_same_with_no_data(tmp_path, monkeypatch):
    # A fresh clone writes (and checks) dvc.yaml before anything is fetched or built
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "data" / "work")
    assert build.dvc_yaml() == build.dvc_yaml_path().read_text()


def test_no_two_stages_write_one_path_and_no_stage_reads_its_own_downstream():
    _assert_dvc_accepts(build.stages())


def test_fresh_clone_plan_builds_every_stage_for_every_year():
    """From an empty fresh clone (every stage stale), `plan_run` schedules all stages from `fetch`
    and `refdata` through every series' render, placement, model training, zone reading, publishing,
    and `shared`, in valid topological order."""
    t = build.stages()
    order = build.plan_run(set(t), None, t)
    assert order == list(t)
    assert set(order[:2]) == {"fetch", "refdata"}
    assert order[-1] == "shared"
    pos = {n: i for i, n in enumerate(order)}
    for n, st in t.items():
        for u in st.upstream:
            assert u in pos and pos[u] < pos[n], f"{n} upstream {u} not before it"
        # Every non-data dep must exist in the repo (no hidden local-only files)
        for d in build.stage_deps(st):
            if not d.startswith("data/"):
                assert (config.PIPELINE_DIR / d).exists(), f"{n} missing repo dep: {d}"
    # Every series has render, streets, warp, and publish stages
    for s in SERIES:
        assert {f"render-{s}", f"streets-{s}", f"warp-{s}", f"publish-{s}"} <= set(t)
    # Every zoning series (14) has a zonereader-publish stage feeding shared
    use_series = {s for s, info in SERIES.items() if info.role == "use"}
    assert len(use_series) == 14
    for s in use_series:
        pub_s = solved.stage_name(s)
        assert pub_s in t and pub_s in t["shared"].upstream
        assert pub_s in t[f"publish-{s}"].upstream
    # All 18 zonereader series (4 pattern + 10 line zoning + 4 line height) are assembled
    assert len(zr_paths.PUBLISHED_SERIES) == 18
    for s in zr_paths.PUBLISHED_SERIES:
        assert f"zonereader-assemble-{s}" in t


def test_placement_and_bootstrap_stages_break_find_warp_cycle():
    t = build.stages()
    # Two-pass find-model bootstrap: find-boot-model (--no-resize) -> find-boot-labels (transforms-only boot
    # placements + 7 lot-labelled training sheets) -> find-model (all-pieces, resize=True, reading boot placements)
    fb = t["find-boot-model"]
    assert fb.command == ("find", "train", "--run", "boot", "--no-resize", "--no-trace") and fb.gpu and not fb.all_cpus
    assert fb.upstream == ("frame",)
    assert {"inputs/find-labels/train", "inputs/find-labels/choose", "inputs/find-labels/test"} <= set(fb.reads)
    assert not any(r.startswith("data/warp/") for r in fb.reads)
    fbl = t["find-boot-labels"]
    assert fbl.command == ("find", "boot-labels") and fbl.gpu and fbl.all_cpus
    assert fbl.upstream == ("find-boot-model", "frame", "place-reference", "refdata")
    assert fbl.writes == ("data/find/boot", "data/find/labels")
    fm = t["find-model"]
    assert fm.command[:7] == ("find", "train", "--run", "all-pieces", "--placement", "boot", "--no-trace")
    assert fm.upstream == ("find-boot-labels", "frame")
    assert {"data/find/boot", "data/find/labels"} <= set(fm.reads)
    assert not any(r.startswith("data/warp/") for r in fm.reads)
    assert fm.writes == (f"{build.FIND_RUN}/model.pt",)
    # frame-calibrate writes git+DVC-tracked artifacts/frame-calibration.json; frame-model trains 2 FrameNet seeds;
    # frame predicts all 22 series. Neither frame-calibrate nor frame-model depends on cutting/mosaic modules.
    fr_c = t["frame-calibrate"]
    assert fr_c.command == ("frame", "--calibrate-only") and fr_c.gpu and fr_c.all_cpus
    assert set(fr_c.upstream) == {f"render-{s}" for s in SERIES}
    assert fr_c.git_writes == ("artifacts/frame-calibration.json",) and fr_c.writes == ()
    assert build.stage_outs(fr_c) == ["artifacts/frame-calibration.json"]
    yaml_txt = build.dvc_yaml()
    assert "      - artifacts/frame-calibration.json:\n          cache: false\n          persist: true" in yaml_txt
    assert "artifacts" not in build._GUARD_PATHS
    fr_m = t["frame-model"]
    assert fr_m.command == ("frame", "--train-only") and fr_m.gpu and not fr_m.all_cpus
    assert set(fr_m.upstream) == {"frame-calibrate", *(f"render-{s}" for s in SERIES)}
    assert "artifacts/frame-calibration.json" in fr_m.reads
    assert build.stage_outs(fr_m) == ["data/frame/model"]
    for st in (fr_c, fr_m):
        deps = build.stage_deps(st)
        for excluded in ("sumrect.py", "look.py", "blocks.py", "corners.py", "shape.py", "run.py"):
            assert f"src/sfzmaps/frame/{excluded}" not in deps, (st.name, excluded)
    fr = t["frame"]
    assert fr.upstream[0] == "frame-model" and fr.gpu and fr.all_cpus
    assert build.stage_outs(fr) == [f"data/frame/{s}" for s in sorted(SERIES)]
    # place-reference runs from refdata alone
    ref = t["place-reference"]
    assert ref.upstream == ("refdata",) and ref.reads == ("data/ref",) and ref.writes == ("data/placeref",)
    # Targeted plan for warp-1921 runs fetch -> render-* -> frame-calibrate -> frame-model -> frame -> ... -> warp-1921
    plan = build.plan_run(set(t), ["warp-1921"], t)
    assert {"frame-calibrate", "frame-model", "find-boot-model", "find-boot-labels", "find-model", "streets-1921", "warp-1921"} <= set(plan)
    assert "streets-1960" not in plan and "warp-1960" not in plan
    # Only pattern series persist whole-sheet finder probability .npz maps; all other streets-* stages skip them.
    pat = set(zr_paths.PATTERN_SERIES)
    for s in sorted(SERIES):
        st = t[f"streets-{s}"]
        if s in pat:
            assert st.command == ("place", "streets", s)
            assert st.writes == (f"{build.FIND_RUN}/sheets/{s}", f"data/streets/{s}")
        else:
            assert st.command == ("place", "streets", s, "--no-save-reads")
            assert st.writes == (f"data/streets/{s}",)


def test_every_warp_reads_only_its_own_series_and_sheet_neighbours():
    t = build.stages()
    for s in sorted(SERIES):
        st = t[f"warp-{s}"]
        assert st.command == ("place", "series", s) and st.all_cpus and not st.gpu
        assert st.upstream == (f"render-{s}", "frame", f"streets-{s}", "place-reference")
        assert {f"data/streets/{s}", f"data/frame/{s}", f"data/work/{s}", "data/placeref",
                "inputs/page_kinds.csv", "inputs/sheet_neighbours.csv", "../pixi.lock"} <= set(st.reads)
        for other in sorted(set(SERIES) - {s}):
            assert f"data/streets/{other}" not in st.reads


def test_zonereader_line_and_pattern_stages_wire_temporal_neighbours_and_height_solves():
    t = build.stages()
    s2000 = zr_paths.SERIES_2000
    r2000 = f"data/zonereader/{s2000}"

    # Line series: GPU wallgrid -> CPU walls (sublots + scoring) -> assemble (including temporal neighbor walls!)
    st_wg = t[f"zonereader-wallgrid-{s2000}"]
    assert st_wg.gpu and set(st_wg.upstream) == {
        "zonereader-inknet", "zonereader-boundary", f"zonereader-lots-{s2000}", f"warp-{s2000}", "frame",
    }
    st_w = t[f"zonereader-walls-{s2000}"]
    assert not st_w.gpu and set(st_w.upstream) == {f"zonereader-wallgrid-{s2000}", f"zonereader-lots-{s2000}"}
    st_a = t[f"zonereader-assemble-{s2000}"]
    assert f"zonereader-walls-{s2000}" in st_a.upstream
    assert f"zonereader-codenet-score-{s2000}" in st_a.upstream
    assert f"zonereader-assemble-{s2000}" not in st_a.upstream
    assert f"{r2000}/page" in st_a.reads
    for nb in zr_paths.temporal_neighbours(s2000):
        assert f"zonereader-walls-{nb}" in st_a.upstream
        assert f"data/zonereader/{nb}/walls" in st_a.reads

    # Non-2000 line assemble stages depend on April-2000's fitted placement_weights.npz
    for other_line in ("1972", "2000-digital-height"):
        st_other = t[f"zonereader-assemble-{other_line}"]
        assert f"zonereader-assemble-{s2000}" in st_other.upstream
        assert f"{r2000}/assemble/placement_weights.npz" in st_other.reads

    # Pattern series: pattern-infer reads streets + page_kinds -> assemble (including temporal neighbor pattern-infer!)
    st_pi = t["zonereader-pattern-infer-1929"]
    assert {"data/streets/1929", "inputs/page_kinds.csv"} <= set(st_pi.reads)
    assert "../docs/research/zoning-districts.csv" in t["zonereader-codenet"].reads
    st_pa = t["zonereader-assemble-1929"]
    assert "zonereader-pattern-infer-1929" in st_pa.upstream
    for nb in ("1921", "1935"):
        assert f"zonereader-pattern-infer-{nb}" in st_pa.upstream
        assert f"data/zonereader/{nb}/pattern" in st_pa.reads

    # Height series solve feeds its period's zonereader-publish stage (no legacy districts_raw!)
    pub2000 = t[f"zonereader-publish-{s2000}"]
    deps2000 = build.stage_deps(pub2000)
    assert not any("districts_raw" in d for d in deps2000)
    assert f"zonereader-assemble-{s2000}" in pub2000.upstream
    assert "zonereader-assemble-2000-digital-height" in pub2000.upstream
    assert "data/zonereader/2000-digital-height/assemble/runs/final.npz" in deps2000
    assert build.stage_outs(pub2000) == [f"data/out/{s2000}/districts/{n}" for n in solved.PUBLISHED]


def test_publish_tiles_stages_and_multi_layer_books():
    t = build.stages()
    p = t["publish-1921"]
    assert p.command == ("tiles", "--year", "1921", "--with-paper") and not p.gpu and not p.all_cpus
    assert p.upstream == ("warp-1921", "render-1921", "seam-model", "zonereader-publish-1921", "refdata")
    assert build.stage_outs(p) == [f"data/out/1921/{f}" for f in TILE_FILES]
    deps = build.stage_deps(p)
    for f in ("stitch.py", "seam.py", "manifest.py", "reviewpage.py", "tiles.py"):
        assert f"src/sfzmaps/{f}" in deps, f
    assert "data/stitch/seam_model.json" in deps
    assert not [d for d in deps if d.startswith("src/sfzmaps/place/")]

    # Height and SU series have no districts folder dependency
    for non_use in ("1990-1996-height", "1990-1996-su"):
        pub = t[f"publish-{non_use}"]
        assert pub.upstream == (f"warp-{non_use}", f"render-{non_use}", "seam-model", "refdata")
        assert f"data/out/{non_use}/districts" not in pub.reads

    # Seam model trains from 2 upstream warps with zero GPU or hand labels
    sm = t["seam-model"]
    assert sm.command == ("seam-model",) and not sm.gpu and sm.all_cpus
    assert build.stage_outs(sm) == ["data/stitch/seam_model.json"]
    assert sm.upstream == ("warp-2000-digital-zoning", "warp-2000-digital-height")

    # Multi-layer books declare their extra stitched PMTiles & inputs.json in publish-<S>
    outs_1972 = build.stage_outs(t["publish-1972"])
    for layer in ("1972", "1972-height", "1972-su"):
        for suffix in (".pmtiles", ".inputs.json", "-paper.pmtiles", "-paper.inputs.json"):
            assert f"data/out/1972/{layer}{suffix}" in outs_1972
    outs_96su = build.stage_outs(t["publish-1996-2000-su"])
    for layer in ("1996-2000-su", "1996-2000-pd", "1996-2000-cz"):
        for suffix in (".pmtiles", ".inputs.json", "-paper.pmtiles", "-paper.inputs.json"):
            assert f"data/out/1996-2000-su/{layer}{suffix}" in outs_96su
    assert "warp-today" not in t and "publish-today" not in t
    assert build.stage_outs(t["today"]) == ["data/out/today/districts"]


def test_a_series_page_patches_are_read_by_its_publish_once_there(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PIPELINE_DIR", tmp_path)
    assert [r for r in build.publish_tiles_stage("1921").reads if r.startswith("inputs/")] == ["inputs/page_kinds.csv"]
    (tmp_path / "inputs" / "1921" / "pages").mkdir(parents=True)
    reads = build.publish_tiles_stage("1921").reads
    assert [r for r in reads if r.startswith("inputs/")] == ["inputs/page_kinds.csv", "inputs/1921/pages"]


def test_the_gpus_turns_are_in_no_stages_code_deps():
    from sfzmaps import fresh
    assert any(p.name == "gpu.py" for p in fresh.code_files(["sfzmaps.zonereader.boundary.train"]))
    for name, st in build.stages().items():
        assert "sfzmaps.gpu" in st.cut and "src/sfzmaps/gpu.py" not in build.stage_deps(st), name
    st = build.Stage("x", ("zonereader", "boundary"), code=("sfzmaps.zonereader.boundary.train",), cut=())
    assert "src/sfzmaps/gpu.py" in build.stage_deps(st)


def test_the_solver_packages_hold_no_module_list():
    for init in ("zonereader/__init__.py", "zonereader/boundary/__init__.py",
                 "zonereader/codenet/__init__.py", "zonereader/pattern/__init__.py"):
        text = (config.PIPELINE_DIR / "src" / "sfzmaps" / init).read_text()
        assert len(text.splitlines()) == 1 and text.startswith('"""'), init


def test_status_keys_with_or_without_a_path_prefix():
    j = json.dumps({"pipeline/dvc.yaml:warp-1921": [], "shared": [], "raw.dvc": []})
    assert build.stale_stages(j) == {"warp-1921", "shared"}
    assert build.stale_stages("{}") == set() == build.stale_stages("")


def test_plan_adds_downstream_and_limits_to_targets():
    t = build.stages()
    su, su2 = "warp-1980-1990-su", "warp-1990-1996-su"
    assert build.plan_run({su}, None, t) == [su, "publish-1980-1990-su"]
    assert build.plan_run({su, su2}, [su], t) == [su]
    assert build.plan_run(set(), [su], t) == []
    assert build.plan_run(set(), [su], t, force=True) == [su]
    with pytest.raises(ValueError):
        build.plan_run(set(), ["nonexistent-stage"], t)


# --- parallel runner & DVC recheck ----------------------------------------------------------

def _table():
    S = build.Stage
    return {"a": S("a", ("x",)), "b": S("b", ("x",)), "c": S("c", ("x",)),
            "z": S("z", ("x",), ("a", "b", "c"))}


def _chain():
    S = build.Stage
    return {"a": S("a", ("x",)), "b": S("b", ("x",), ("a",)), "c": S("c", ("x",), ("b",)),
            "d": S("d", ("x",))}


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


def test_a_stage_planned_only_for_its_upstream_is_checked_again_once_that_is_recorded():
    events = []
    still_stale = {"b": False, "c": True}

    def recheck(n):
        events.append(("recheck", n))
        return still_stale[n]

    res = build.run_build(["a", "b", "c"], _chain(), 1, run_stage=lambda n: events.append(("run", n)),
                          commit=lambda n: events.append(("commit", n)), recheck=recheck, must_run={"a"})
    assert events == [("run", "a"), ("commit", "a"), ("recheck", "b"), ("recheck", "c"), ("run", "c"),
                      ("commit", "c")]
    assert res.ok and res.ran == ["a", "c"] and res.fresh == ["b"] and not res.skipped


def test_stale_stages_always_run_and_a_clean_upstream_frees_its_downstream():
    asked = []
    res = build.run_build(["a", "b", "c", "d"], _chain(), 2, run_stage=lambda n: None, commit=lambda n: None,
                          recheck=lambda n: asked.append(n) or False, must_run={"a", "c", "d"})
    assert asked == ["b"] and sorted(res.ran) == ["a", "c", "d"] and res.fresh == ["b"] and res.ok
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
        return {"zonereader-lots": _Done(0, "{}"),
                "zonereader-prints": _Done(0, json.dumps({"dvc.yaml:zonereader-prints": [
                    {"changed deps": {"data/zonereader/lots": "modified"}}]})),
                "zonereader-labels": _Done(1, "")}[args[-1]]

    assert build.still_stale("zonereader-lots", dvc) == (False, [])
    assert build.still_stale("zonereader-prints", dvc) == (True, ["data/zonereader/lots"])
    assert build.still_stale("zonereader-labels", dvc) == (True, [])
    assert calls == [("status", "--json", n) for n in ("zonereader-lots", "zonereader-prints", "zonereader-labels")]


def test_a_build_asks_dvc_again_about_the_stages_after_a_stale_one(monkeypatch, tmp_path, capsys):
    import types
    table = _chain()
    yaml = tmp_path / "dvc.yaml"
    yaml.write_text("stages\n")
    for name, value in (("stages", lambda: table), ("dvc_yaml", lambda: "stages\n"), ("dvc_yaml_path", lambda: yaml),
                        ("require_toolchain", lambda system_tools: None), ("git_dirty", lambda *a: []),
                        ("git_head", lambda: "head")):
        monkeypatch.setattr(build, name, value)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    asked, ran = [], []

    def dvc(*args, check=True):
        asked.append(args)
        if args == ("status", "--json"):
            return _Done(0, json.dumps({"dvc.yaml:a": [{"changed deps": {"inputs/a": "modified"}}]}))
        if args[:2] == ("status", "--json"):
            return _Done(0, json.dumps({"c": [{"changed deps": {"inputs/c": "modified"}}]} if args[2] == "c" else {}))
        return _Done(0, "")

    monkeypatch.setattr(build, "dvc", dvc)
    monkeypatch.setattr(build, "subprocess", types.SimpleNamespace(
        STDOUT=-2, run=lambda argv, **kw: ran.append((argv[-1], kw["env"]["SFZMAPS_DVC_CHANGED_DEPS"])) or _Done(0, "")))
    assert build.build(None, 1, dry_run=False, force=False) == 0
    assert asked == [("status", "--json"), ("commit", "--force", "a"), ("status", "--json", "b"),
                     ("status", "--json", "c"), ("commit", "--force", "c")]
    assert ran == [("a", '["inputs/a"]'), ("c", '["inputs/c"]')]
    out = capsys.readouterr().out
    assert "b, c only if still stale" in out and "up to date after its upstreams: b" in out


def test_one_build_at_a_time(tmp_path):
    with build.build_lock(tmp_path / "l"):
        with pytest.raises(SystemExit, match="another build"):
            with build.build_lock(tmp_path / "l"):
                pass


def test_build_cli_lists_stages_and_checks_dvc_yaml(monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps.cli import app
    r = CliRunner().invoke(app, ["build", "--list"])
    assert r.exit_code == 0 and "fetch" in r.output and "warp-1921" in r.output and "shared" in r.output
    r = CliRunner().invoke(app, ["build", "--force"])
    assert r.exit_code != 0
    monkeypatch.setattr(build, "dvc_yaml", lambda: "different\n")
    r = CliRunner().invoke(app, ["build", "--dry-run"])
    assert r.exit_code != 0 and "dvc.yaml is out of date" in str(r.exception or r.output)


def test_a_failed_record_is_reported_not_raised():
    def commit(n):
        if n == "a":
            raise RuntimeError("dvc commit: lock")
    res = build.run_build(["a", "b"], _table(), 2, run_stage=lambda n: None, commit=commit)
    assert "recording it failed" in res.failed["a"] and set(res.ran) == {"a", "b"} and not res.ok


def test_gpu_and_all_cpus_resource_slots_overlap_without_contending():
    S = build.Stage
    # g1/g2 use GPU only (never overlap each other, DO overlap CPU and all_cpus stages);
    # w1/w2 use all CPUs (never overlap each other or normal CPU stages, DO overlap GPU);
    # x uses both GPU and all CPUs (runs strictly alone); c1/c2 are normal CPU stages.
    t = {
        "g1": S("g1", ("x",), gpu=True),
        "g2": S("g2", ("x",), gpu=True),
        "w1": S("w1", ("x",), all_cpus=True),
        "w2": S("w2", ("x",), all_cpus=True),
        "c1": S("c1", ("x",)),
        "c2": S("c2", ("x",)),
        "x": S("x", ("x",), ("g1",), gpu=True, all_cpus=True),
    }
    live, spans, lock = set(), {}, threading.Lock()

    def run(n):
        with lock:
            spans[n] = set(live)
            for m in live:
                spans[m].add(n)
            live.add(n)
        time.sleep(0.05)
        with lock:
            live.discard(n)

    res = build.run_build(list(t), t, 4, run_stage=run, commit=lambda n: None)
    assert res.ok and sorted(res.ran) == sorted(t)
    # GPU stages never overlap each other or x
    assert "g2" not in spans["g1"] and "x" not in spans["g1"] and "x" not in spans["g2"]
    # all_cpus stages never overlap each other, normal CPU stages, or x
    assert not (spans["w1"] & {"w2", "c1", "c2", "x"})
    assert not (spans["w2"] & {"w1", "c1", "c2", "x"})
    # x (gpu + all_cpus) runs strictly alone
    assert not spans["x"]
    # GPU stages DO overlap with all_cpus stages, and normal CPU stages overlap each other
    assert (spans["g1"] | spans["g2"]) & {"w1", "w2"}
    assert "c2" in spans["c1"]


def test_gpu_stage_overlaps_normal_cpu_stages_up_to_jobs():
    S = build.Stage
    t = {
        "g1": S("g1", ("x",), gpu=True),
        "g2": S("g2", ("x",), gpu=True),
        "c1": S("c1", ("x",)),
        "c2": S("c2", ("x",)),
        "c3": S("c3", ("x",)),
    }
    live, spans, peak, lock = set(), {}, 0, threading.Lock()

    def run(n):
        nonlocal peak
        with lock:
            spans[n] = set(live)
            for m in live:
                spans[m].add(n)
            live.add(n)
            peak = max(peak, len(live))
        time.sleep(0.05)
        with lock:
            live.discard(n)

    res = build.run_build(list(t), t, 4, run_stage=run, commit=lambda n: None)
    assert res.ok and peak == 4
    assert "g2" not in spans["g1"]
    assert {"c1", "c2", "c3"} <= spans["g1"]


def test_run_stage_executes_command_and_raises_on_nonzero():
    got = []
    build.run_stage("warp-1921", run=lambda argv, env: got.append(argv) or (0, ""))
    assert got == [["place", "series", "1921"]]
    with pytest.raises(build.StageFailed, match="exit 2"):
        build.run_stage("warp-1921", run=lambda argv, env: (2, "boom"))


def test_run_build_schedules_higher_priority_stages_first():
    S = build.Stage
    t = {
        "small": S("small", ("x",), priority=11),
        "big": S("big", ("x",), priority=27),
        "mid": S("mid", ("x",), priority=19),
    }
    started = []
    res = build.run_build(["small", "big", "mid"], t, 1, run_stage=started.append, commit=lambda n: None)
    assert res.ok and started == ["big", "mid", "small"]
    # High-priority normal CPU stages must not starve ready all_cpus stages
    t2 = {
        "pub1": S("pub1", ("x",), priority=27),
        "pub2": S("pub2", ("x",), priority=27),
        "warp": S("warp", ("x",), all_cpus=True, priority=0),
    }
    order2 = []
    res2 = build.run_build(["pub1", "pub2", "warp"], t2, 2, run_stage=order2.append, commit=lambda n: None)
    assert res2.ok and order2[0] == "warp"
    # Real table: multi-layer books (1972) have higher priority than 2-layer books (1960)
    real = build.stages()
    assert real["publish-1972"].priority > real["publish-1960"].priority


def test_build_sets_stage_threads_for_concurrent_non_all_cpus_stages(monkeypatch, tmp_path):
    import types

    S = build.Stage
    table = {"a": S("a", ("x",)), "b": S("b", ("x",), all_cpus=True)}
    yaml = tmp_path / "dvc.yaml"
    yaml.write_text("stages\n")
    for name, value in (("stages", lambda: table), ("dvc_yaml", lambda: "stages\n"), ("dvc_yaml_path", lambda: yaml),
                        ("require_toolchain", lambda system_tools: None), ("git_dirty", lambda *a: []),
                        ("git_head", lambda: "head")):
        monkeypatch.setattr(build, name, value)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.delenv("SFZMAPS_STAGE_THREADS", raising=False)
    monkeypatch.setattr(build.os, "cpu_count", lambda: 10)

    seen_env = {}

    def fake_dvc(*args, check=True):
        if args == ("status", "--json"):
            return _Done(0, json.dumps({"a": [], "b": []}))
        return _Done(0, "")

    def fake_run(argv, **kw):
        seen_env[argv[-1]] = kw["env"].get("SFZMAPS_STAGE_THREADS")
        return _Done(0, "")

    monkeypatch.setattr(build, "dvc", fake_dvc)
    monkeypatch.setattr(build, "subprocess", types.SimpleNamespace(STDOUT=-2, run=fake_run))
    assert build.build(None, 4, dry_run=False, force=False) == 0
    assert seen_env["a"] == "3"     # ceil(10 / 4) = 3 threads for concurrent non-all_cpus stages
    assert seen_env["b"] is None    # all_cpus stages keep full host concurrency
