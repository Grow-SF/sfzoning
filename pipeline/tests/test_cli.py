import types
from pathlib import Path

import pytest

from sfzmaps import runner
from sfzmaps.pages import Page
from sfzmaps.place import switch


def test_cli_run_all_continues_past_a_failing_series(monkeypatch):
    """M3: one series failing to publish does not stop `run --all`; failures are summarized."""
    import subprocess

    from typer.testing import CliRunner

    from sfzmaps import cli, pages, stitch
    from sfzmaps.sources import datasf

    monkeypatch.setattr(datasf, "load_reference", lambda: None)
    monkeypatch.setattr(pages, "discover", lambda: [Page(s, "1", Path("x"), None) for s in ("a", "b", "c")])
    ran, published = [], []
    monkeypatch.setattr(runner, "run_series", lambda s, **k: ran.append(s) or {})

    def publish(s, *a, **k):
        if s == "b":
            raise subprocess.CalledProcessError(1, ["gdalbuildvrt"])
        published.append(s)
    monkeypatch.setattr(cli, "_publish", publish)
    res = CliRunner().invoke(cli.app, ["run", "--all"])
    assert ran == ["a", "b", "c"] and published == ["a", "c"]
    assert res.exit_code == 1 and "1 series failed" in res.output and "b: CalledProcessError" in res.output

    # `tiles` reports any error as one line, not only RuntimeError
    monkeypatch.setattr(stitch, "load_scores", lambda s: (_ for _ in ()).throw(subprocess.CalledProcessError(1, ["gdal"])))
    monkeypatch.setattr(cli, "_publish", lambda *a: stitch.load_scores("b"))
    res = CliRunner().invoke(cli.app, ["tiles", "--year", "b"])
    assert res.exit_code == 1 and "error: CalledProcessError" in res.output


def test_cli_districts_series_and_all(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from sfzmaps import cli, reviewpage
    from sfzmaps.districts import assemble
    from sfzmaps.districts.series import SERIES

    ran, pages = [], []
    monkeypatch.setattr(assemble, "run_series",
                        lambda s, **k: ran.append((s, k.get("sheets"))) or tmp_path)
    monkeypatch.setattr(reviewpage, "write", lambda s: pages.append(s) or tmp_path / "review.html")
    res = CliRunner().invoke(cli.app, ["districts", "--series", "1948", "--sheet", "1"])
    assert res.exit_code == 0, res.output
    assert ran == [("1948", ["1"])] and pages == []      # partial: no review page

    ran.clear(), pages.clear()
    res = CliRunner().invoke(cli.app, ["districts", "--series", "today"])
    assert res.exit_code == 0 and ran == [("today", None)] and pages == []

    ran.clear(), pages.clear()
    res = CliRunner().invoke(cli.app, ["districts", "--all"])
    assert res.exit_code == 0, res.output
    names = [s for s, _ in ran]
    assert set(names) == {s for s, i in SERIES.items() if i.role != "skip"} | {"today"}
    assert "2000-digital-zoning" in pages and "2000-digital-height" not in pages

    res = CliRunner().invoke(cli.app, ["districts", "--series", "2000-digital-su"])
    assert res.exit_code != 0
    res = CliRunner().invoke(cli.app, ["districts"])
    assert res.exit_code != 0


def test_cli_districts_quota_aborts_with_resume_hint(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from sfzmaps import cli, llm, reviewpage
    from sfzmaps.districts import assemble

    ran = []

    def run(s, **k):
        ran.append(s)
        if s == "1960":
            raise llm.LLMQuotaError("Organization spend limit reached")
        return tmp_path

    monkeypatch.setattr(assemble, "run_series", run)
    monkeypatch.setattr(reviewpage, "write", lambda s: tmp_path / "review.html")
    res = CliRunner().invoke(cli.app, ["districts", "--all"])
    assert res.exit_code == cli.PAID_READ_EXIT
    assert ran[-1] == "1960" and "1964" not in ran          # the loop stopped
    assert "series failed" not in res.output
    assert "resume" in res.output and "sfzmaps districts --all" in res.output
    assert "1960" in res.output.split("not finished:")[1]


def test_cli_run_auth_aborts_with_resume_hint(monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps import cli, llm, pages, runner
    from sfzmaps.sources import datasf

    monkeypatch.setattr(datasf, "load_reference", lambda: None)
    monkeypatch.setattr(pages, "discover", lambda: [types.SimpleNamespace(series=s) for s in ("1921", "1948")])
    ran = []

    def rs(s, **k):
        ran.append(s)
        raise llm.LLMAuthError("OPENAI_API_KEY missing or invalid")

    monkeypatch.setattr(runner, "run_series", rs)
    res = CliRunner().invoke(cli.app, ["run", "--all"])
    assert res.exit_code == cli.PAID_READ_EXIT and ran == ["1921"]
    assert "series failed" not in res.output and "sfzmaps run --all" in res.output


def test_cli_republish_and_cache_only_never_reach_network(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from sfzmaps import cli, llm, reviewpage
    from sfzmaps.districts import assemble

    seen = []
    monkeypatch.setattr(assemble, "republish", lambda s, **k: seen.append(("re", s, llm.CACHE_ONLY)) or tmp_path)
    monkeypatch.setattr(assemble, "run_series",
                        lambda s, **k: seen.append(("run", s, k.get("cache_only"))) or tmp_path)
    monkeypatch.setattr(reviewpage, "write", lambda s: tmp_path / "review.html")
    res = CliRunner().invoke(cli.app, ["districts", "--republish", "--all"])
    assert res.exit_code == 0, res.output
    assert {s for _, s, _ in seen} == {"1921", "1929", "1935", "1948", "1960", "1964", "1968", "1972",
                                       "1975", "1980", "1980-1990-zoning", "1990-1996-zoning",
                                       "1996-2000-zoning", "2000-digital-zoning", "today"}
    assert all(k == "re" and co for k, _, co in seen)
    seen.clear()
    res = CliRunner().invoke(cli.app, ["districts", "--series", "1960", "--cache-only"])
    assert res.exit_code == 0 and seen == [("run", "1960", True)]


def test_cli_districts_status(monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps import cli
    from sfzmaps.districts import assemble

    monkeypatch.setattr(assemble, "status_rows", lambda: [
        {"series": "1960", "use": {"reader": "B", "region_read": True, "git": "abc1234",
                                   "read_at": "2026-10-30T04:00"}, "height": None,
         "has_height": False, "needs_rerun": False, "rerun": []}])
    res = CliRunner().invoke(cli.app, ["districts", "--status"])
    assert res.exit_code == 0, res.output
    assert "1960" in res.output and "region-read abc1234" in res.output and "no" in res.output


def test_cli_downloads_rejects_unknown_series(monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps import build, cli, downloads

    monkeypatch.setattr(build, "require_toolchain", lambda s: None)
    monkeypatch.setattr(downloads, "catalog", lambda: [])
    res = CliRunner().invoke(cli.app, ["downloads", "--series", "nope"])
    assert res.exit_code != 0 and "nope" in res.output


def test_cli_downloads_listed(monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps import cli

    res = CliRunner().invoke(cli.app, ["--help"])
    assert "downloads" in res.output
    res = CliRunner().invoke(cli.app, ["downloads", "--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    import re
    assert res.exit_code == 0 and "--series" in re.sub(r"\x1b\[[0-9;]*m", "", res.output)


def _frame_stubs(monkeypatch, tmp_path, stale=None, test_sheets=(("s", "2"),)):
    """Everything `frame` calls, recording its calls ("turn" when a GPU turn is entered; the run's steps enter the
    turn they are given, as the real ones do around their GPU work); the output folder is `tmp_path`.  `stale` is
    what `model_stale` says (None: the model is current); `test_sheets` the test set (the training set is s/1)."""
    import contextlib

    from sfzmaps import gpu
    from sfzmaps.frame import data as fd
    from sfzmaps.frame import look
    from sfzmaps.frame import run as fr

    calls = []
    monkeypatch.setattr(fd, "OUT", tmp_path)
    monkeypatch.setattr(fd, "labelled_sheets", lambda *a, **k: [("s", "1")])
    monkeypatch.setattr(fd, "test_sheets", lambda *a, **k: list(test_sheets))

    @contextlib.contextmanager
    def turn(*a, **k):
        calls.append("turn")
        yield
    monkeypatch.setattr(gpu, "gpu_turn", turn)

    def step(name):
        def run_step(*a, turn=None, **k):
            if turn is not None:
                with turn():
                    pass
            calls.append((name, list(a[1])) if name == "predict_series" else name)
            return {}
        return run_step
    for name in ("fit", "score_dev", "score_test", "predict_all", "predict_series"):
        monkeypatch.setattr(fr, name, step(name))
    monkeypatch.setattr(fr, "model_stale", lambda out: calls.append("model_stale") or stale)
    monkeypatch.setattr(fr, "check_disk", lambda out: calls.append("check_disk"))
    monkeypatch.setattr(fr, "format_split", lambda r: "split table")
    monkeypatch.setattr(look, "series_mosaics", lambda out, only=None: calls.append(("mosaics", out, only)) or [])
    monkeypatch.setattr(look, "closeups", lambda out: calls.append("closeups"))
    monkeypatch.setattr(look, "set_mosaic", lambda out, name: calls.append(("set mosaic", name)) or out / name)
    return calls


def test_cli_frame_test_refuses_an_overlap_before_any_gpu_work(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from sfzmaps import cli

    for flags in (["--test"], ["--dev"], [], ["--predict-only"]):
        calls = _frame_stubs(monkeypatch, tmp_path, stale="model.json is missing", test_sheets=[("s", "1")])
        res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", *flags])
        assert res.exit_code == 1 and "s/1" in res.output, flags
        assert calls == [], flags


@pytest.mark.parametrize("flags, step", [([], "predict_all"), (["--dev"], "score_dev"), (["--test"], "score_test")])
def test_cli_frame_fits_first_in_a_gpu_turn_only_when_the_model_is_stale(monkeypatch, tmp_path, flags, step):
    from typer.testing import CliRunner

    from sfzmaps import cli

    calls = _frame_stubs(monkeypatch, tmp_path, stale="model.json is missing")
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", *flags])
    assert res.exit_code == 0, res.output
    fit = calls.index("fit")
    assert calls[fit - 1] == "turn" and fit < calls.index(step)               # fitted in a GPU turn, then the step
    calls = _frame_stubs(monkeypatch, tmp_path, stale=None)
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", *flags])
    assert res.exit_code == 0, res.output
    assert "fit" not in calls and step in calls                                 # current: no fit


def test_cli_frame_predict_only_refuses_a_stale_model_before_any_gpu_work(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from sfzmaps import cli
    from sfzmaps.frame import run as fr

    calls = _frame_stubs(monkeypatch, tmp_path, stale="the reducer changed")
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--predict-only"])
    assert res.exit_code == 1 and "the reducer changed" in res.output and "sfzmaps frame" in res.output
    assert calls == ["check_disk", "model_stale"]

    def full(out):
        raise fr.DiskFull("only 3.0 GB free; predicting every page needs 20 GB free")
    monkeypatch.setattr(fr, "check_disk", full)
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--predict-only"])
    assert res.exit_code == 1 and "20 GB" in res.output                        # a full disk: an error, not a crash


def test_cli_frame_series_predicts_only_those_series_in_a_gpu_turn_and_names_the_refit(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from sfzmaps import cli

    from sfzmaps.frame import run as fr
    real = fr.predict_series
    calls = _frame_stubs(monkeypatch, tmp_path)
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--predict-only", "--series", "1921", "--series",
                                       "2000-digital-zoning"])
    assert res.exit_code == 0, res.output
    # the stage's work goes through frame.run.predict_stage (its tracked code): predict_series in one GPU turn
    assert calls == ["turn", ("predict_series", ["1921", "2000-digital-zoning"]),
                     ("mosaics", tmp_path, {"1921", "2000-digital-zoning"}), "closeups"]
    calls = _frame_stubs(monkeypatch, tmp_path)
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--series", "1921"])
    assert res.exit_code == 2 and "--predict-only" in res.output and calls == []   # never a fit for some series
    calls = _frame_stubs(monkeypatch, tmp_path, stale="the pages changed since the fit")
    monkeypatch.setattr(fr, "predict_series", real)
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--predict-only", "--series", "1921"])
    assert res.exit_code == 1 and "sfzmaps build --force frame-model" in res.output
    assert calls == ["check_disk", "model_stale"]

def test_warp_with_no_series_skips_the_switched_ones_and_refuses_one_named(monkeypatch):     # design §20 test 9
    import contextlib

    from typer.testing import CliRunner

    from sfzmaps import build, cli, gpu
    from sfzmaps.place import switch
    from sfzmaps.sheetwarp import run as sheetwarp
    from sfzmaps.sheetwarp import sheet

    warped = []
    monkeypatch.setattr(switch, "SWITCHED", frozenset({"1921"}))
    monkeypatch.setattr(sheet, "placed_sheets", lambda s: ["x"] if s in ("1921", "1948") else [])
    monkeypatch.setattr(sheetwarp, "correct_series", lambda s, jobs, force: warped.append(s))
    monkeypatch.setattr(build, "require_toolchain", lambda system_tools: None)
    monkeypatch.setattr(gpu, "gpu_turn", lambda *a, **k: contextlib.nullcontext())
    res = CliRunner().invoke(cli.app, ["warp"])
    assert res.exit_code == 0, res.output
    assert warped == ["1948"] and "1921: left out" in res.output
    res = CliRunner().invoke(cli.app, ["warp", "1948", "1921"])
    assert res.exit_code == 2 and warped == ["1948"]
    shown = " ".join(res.output.replace("│", " ").split())                 # the message as one line, out of its box
    assert "1921 is placed by `sfzmaps place series`; run `sfzmaps build warp-1921`" in shown


def _publish_spies(monkeypatch, calls, fail_paper=False, fail_review=False):
    """The writes a publish makes, recorded in order: each layer (series, scores, paper, min_zoom, max_zoom), the
    manifest (series, scores, tile report) and the review page (series); and runner._warp_checked failing."""
    from sfzmaps import manifest, reviewpage, stitch, tiles

    scores = {"s1": "score"}
    report = tiles.TileReport(3, {11: 3})
    monkeypatch.setattr(stitch, "load_scores", lambda s: scores)

    def layer(series, scores=None, *, paper=False, min_zoom=None, max_zoom=None, force=False):
        if paper and fail_paper:
            raise RuntimeError(f"no warped sheets for series {series}")
        calls.append(("layer", series, scores, paper, min_zoom, max_zoom))
        return Path(f"{series}.pmtiles"), report, True

    def review(series):
        if fail_review:
            raise OSError("no ogr2ogr")
        calls.append(("review", series))
        return Path("review.html")
    monkeypatch.setattr(stitch, "publish_layer", layer)
    monkeypatch.setattr(manifest, "write", lambda s, sc, r: calls.append(("manifest", s, sc, r)) or Path("m.json"))
    monkeypatch.setattr(reviewpage, "write", review)
    monkeypatch.setattr(runner, "_warp_checked", lambda *a, **k: pytest.fail("re-warped a sheet"))
    return scores, report


def test_tiles_with_paper_publishes_both_layers_and_never_rewarps(monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps import cli

    calls = []
    scores, report = _publish_spies(monkeypatch, calls)
    res = CliRunner().invoke(cli.app, ["tiles", "--year", "1921", "--with-paper", "--max-zoom", "17"])
    assert res.exit_code == 0, res.output
    # the ink layer, the manifest, the review page (which reads that manifest), then the paper layer alone: never
    # `paper`'s re-warp
    assert calls == [("layer", "1921", scores, False, 11, 17), ("manifest", "1921", scores, report),
                     ("review", "1921"), ("layer", "1921", None, True, 11, 17)]
    calls.clear()
    res = CliRunner().invoke(cli.app, ["tiles", "--year", "1921"])
    assert res.exit_code == 0 and [c[0] for c in calls] == ["layer", "manifest", "review"]   # the ink layer alone
    # a paper layer that cannot be built fails the command (a stage must not record a layer it did not make)
    calls.clear()
    _publish_spies(monkeypatch, calls, fail_paper=True)
    res = CliRunner().invoke(cli.app, ["tiles", "--year", "1921", "--with-paper"])
    assert res.exit_code == 1 and "no warped sheets for series 1921" in res.output


def test_the_stages_publish_fails_on_a_failing_review_page_and_a_manual_one_reports_it(monkeypatch):
    # `tiles --with-paper` (stage publish-<S>, which declares review.html and changes.wgs84.geojson): a failing review
    # page fails the command, before the paper layer, so a build never records an old or half-written page as fresh
    from typer.testing import CliRunner

    from sfzmaps import cli

    calls = []
    scores, report = _publish_spies(monkeypatch, calls, fail_review=True)
    res = CliRunner().invoke(cli.app, ["tiles", "--year", "1921", "--with-paper"])
    assert res.exit_code == 1 and "error: OSError: no ogr2ogr" in res.output
    assert calls == [("layer", "1921", scores, False, 11, 18), ("manifest", "1921", scores, report)]
    # without it (a manual publish): reported, the command succeeds, as before
    calls.clear()
    res = CliRunner().invoke(cli.app, ["tiles", "--year", "1921"])
    assert res.exit_code == 0 and "review page skipped (OSError: no ogr2ogr)" in res.output and len(calls) == 2


def test_an_unswitched_series_is_published_as_before(monkeypatch):
    """The three writes of the publish before it moved into `reviewpage.publish_series` (cli._publish at 900cbcd):
    `stitch.publish_layer(series, scores, min_zoom=11, max_zoom=18)`, `manifest.write(series, scores, report)`,
    `reviewpage.write(series)`, in that order, from `run` and `tiles`; a failing review page is reported, not raised."""
    from typer.testing import CliRunner

    from sfzmaps import cli, pages
    from sfzmaps.sources import datasf

    monkeypatch.setattr(switch, "SWITCHED", frozenset({"1921"}))     # 1948 stands for an unswitched series
    monkeypatch.setattr(datasf, "load_reference", lambda: None)
    monkeypatch.setattr(pages, "discover", lambda: [Page("1948", "s1", Path("x"), None)])
    monkeypatch.setattr(runner, "run_series", lambda s, **k: {})
    calls = []
    scores, report = _publish_spies(monkeypatch, calls)
    before = [("layer", "1948", scores, False, 11, 18), ("manifest", "1948", scores, report), ("review", "1948")]
    for argv in (["run", "--year", "1948"], ["tiles", "--year", "1948"]):
        calls.clear()
        res = CliRunner().invoke(cli.app, argv)
        assert res.exit_code == 0, res.output
        assert calls == before, argv
    calls.clear()
    _publish_spies(monkeypatch, calls, fail_review=True)
    res = CliRunner().invoke(cli.app, ["tiles", "--year", "1948"])
    assert res.exit_code == 0 and calls == before[:2] and "review page skipped (OSError: no ogr2ogr)" in res.output


def test_run_publishes_a_switched_series_only_through_its_stage(monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps import cli, pages
    from sfzmaps.sources import datasf

    monkeypatch.setattr(switch, "SWITCHED", frozenset({"1921"}))     # 1948 stands for an unswitched series
    monkeypatch.setattr(datasf, "load_reference", lambda: None)
    monkeypatch.setattr(pages, "discover", lambda: [Page(s, "s1", Path("x"), None) for s in ("1921", "1948")])
    ran, published = [], []
    monkeypatch.setattr(runner, "run_series", lambda s, **k: ran.append(s) or {})
    monkeypatch.setattr(cli, "_publish", lambda s, *a, **k: published.append(s))
    res = CliRunner().invoke(cli.app, ["run", "--year", "1921", "--no-publish"])     # the edition's command
    assert res.exit_code == 0, res.output
    assert ran == ["1921"] and published == []
    # named without --no-publish: refused before running anything, naming the stage
    res = CliRunner().invoke(cli.app, ["run", "--year", "1921"])
    shown = " ".join(res.output.replace("│", " ").split())
    assert res.exit_code == 2 and ran == ["1921"] and "sfzmaps build publish-1921" in shown and "--no-publish" in shown
    # a partial run publishes nothing anyway: allowed
    res = CliRunner().invoke(cli.app, ["run", "--year", "1921", "--sheet", "s1"])
    assert res.exit_code == 0 and ran == ["1921", "1921"] and published == []
    # --all: every series run, the switched one left unpublished
    res = CliRunner().invoke(cli.app, ["run", "--all"])
    assert res.exit_code == 0, res.output
    assert ran[-2:] == ["1921", "1948"] and published == ["1948"]
    assert "1921: not published (1921 is placed by the stitch" in res.output


def test_paper_leaves_a_switched_series_to_its_stage(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from sfzmaps import cli, config, fresh, reading, stitch, tiles
    from sfzmaps.transform import SheetTransform

    monkeypatch.setattr(switch, "SWITCHED", frozenset({"1921"}))     # 1948 stands for an unswitched series
    monkeypatch.setattr(config, "WORK_DIR", tmp_path)
    for s in ("1921", "1948"):
        d = tmp_path / s / "s1"
        d.mkdir(parents=True)
        for f in ("transform.json", "page.png", "page.json", "warped.tif"):
            (d / f).write_text("{}")
    warped, layers = [], []
    monkeypatch.setattr(fresh, "is_fresh", lambda out, srcs, force: False)
    monkeypatch.setattr(fresh, "record", lambda out, srcs: None)
    monkeypatch.setattr(SheetTransform, "from_json", classmethod(lambda cls, j, folder=None: "T"))
    monkeypatch.setattr(reading, "load_page", lambda p: types.SimpleNamespace(mask_boxes=[]))
    monkeypatch.setattr(runner, "_warp_checked", lambda png, t, boxes, out, paper: warped.append(out))
    monkeypatch.setattr(stitch, "publish_layer", lambda s, paper, min_zoom, max_zoom, force: layers.append(
        (s, paper, min_zoom, max_zoom)) or (Path("p.pmtiles"), tiles.TileReport(1, {}), True))
    res = CliRunner().invoke(cli.app, ["paper", "--all"])
    assert res.exit_code == 0, res.output
    # the unswitched series re-warped from data/work and published as before; the switched one neither
    assert warped == [tmp_path / "1948" / "s1" / "warped_paper.tif"] and layers == [("1948", True, 11, 18)]
    assert "1921: left out (1921 is placed by the stitch" in res.output and "1948: 1 sheets warped" in res.output
    res = CliRunner().invoke(cli.app, ["paper", "--year", "1921"])
    shown = " ".join(res.output.replace("│", " ").split())
    assert res.exit_code == 2 and "sfzmaps build publish-1921" in shown and len(warped) == 1 and len(layers) == 1


def test_districts_without_the_review_page(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from sfzmaps import cli, reviewpage
    from sfzmaps.districts import assemble

    ran, written = [], []
    monkeypatch.setattr(assemble, "run_series", lambda s, **k: ran.append(s) or tmp_path)
    monkeypatch.setattr(reviewpage, "write", lambda s: written.append(s) or tmp_path / "review.html")
    res = CliRunner().invoke(cli.app, ["districts", "--series", "1921", "--no-review-page"])
    assert res.exit_code == 0, res.output
    assert ran == ["1921"] and written == []
    res = CliRunner().invoke(cli.app, ["districts", "--series", "1921"])
    assert res.exit_code == 0 and written == ["1921"]
