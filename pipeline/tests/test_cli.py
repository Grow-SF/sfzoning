import types
from pathlib import Path

import pytest

from sfzmaps import runner
from sfzmaps.pages import Page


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
    monkeypatch.setattr(assemble, "republish", lambda s, **k: ran.append(s) or tmp_path)
    monkeypatch.setattr(reviewpage, "write", lambda s: pages.append(s) or tmp_path / "review.html")
    res = CliRunner().invoke(cli.app, ["districts", "--series", "today"])
    assert res.exit_code == 0 and ran == ["today"] and pages == []

    ran.clear(), pages.clear()
    res = CliRunner().invoke(cli.app, ["districts", "--all"])
    assert res.exit_code == 0, res.output
    assert set(ran) == {s for s, i in SERIES.items() if i.role == "use"} | {"today"}
    assert "2000-digital-zoning" in pages and "2000-digital-height" not in pages

    res = CliRunner().invoke(cli.app, ["districts", "--series", "2000-digital-su"])
    assert res.exit_code != 0
    res = CliRunner().invoke(cli.app, ["districts"])
    assert res.exit_code != 0


def test_cli_districts_status(monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps import cli
    from sfzmaps.districts import assemble

    monkeypatch.setattr(assemble, "status_rows", lambda: [
        {"series": "1960", "published": True,
         "codes": {"run_sha256": "abc12345deadbeef", "mean_confidence": 0.91},
         "has_height": False, "height_solved": False, "current": True}])
    res = CliRunner().invoke(cli.app, ["districts", "--status"])
    assert res.exit_code == 0, res.output
    assert "1960" in res.output and "zonereader abc12345" in res.output and "yes" in res.output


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


def _frame_stubs(monkeypatch, tmp_path, stale=None, test_sheets=(("s", "2"),), *, cal_stale=None, dev_stale=None):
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
    for name in ("calibrate_model", "fit", "score_dev", "score_test", "predict_all", "predict_series"):
        monkeypatch.setattr(fr, name, step(name))
    monkeypatch.setattr(fr, "calibration_stale", lambda *a, **k: calls.append("calibration_stale") or cal_stale)
    monkeypatch.setattr(fr, "dev_logits_stale", lambda *a, **k: calls.append("dev_logits_stale") or dev_stale)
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

    for flags in (["--test"], ["--dev"], [], ["--predict-only"], ["--calibrate-only"], ["--train-only"]):
        calls = _frame_stubs(monkeypatch, tmp_path, stale="model.json is missing", test_sheets=[("s", "1")])
        res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", *flags])
        assert res.exit_code == 1 and "s/1" in res.output, flags
        assert calls == [], flags


@pytest.mark.parametrize("flags, step", [([], "predict_all"), (["--test"], "score_test")])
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


def test_cli_frame_calibrate_train_and_dev_paths(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from sfzmaps import cli
    from sfzmaps.frame import run as fr

    calls = _frame_stubs(monkeypatch, tmp_path)
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--calibrate-only"])
    assert res.exit_code == 0, res.output
    assert calls == ["turn", "calibrate_model"]

    # --train-only fits inside a GPU turn, and surfaces StaleFeatures cleanly as exit 1
    calls = _frame_stubs(monkeypatch, tmp_path)
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--train-only"])
    assert res.exit_code == 0, res.output
    assert calls == ["turn", "fit"]
    calls = _frame_stubs(monkeypatch, tmp_path)
    monkeypatch.setattr(fr, "fit", lambda *a, **k: (_ for _ in ()).throw(fr.StaleFeatures("calibration missing")))
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--train-only"])
    assert res.exit_code == 1 and "calibration missing" in res.output

    # Default / --test auto-calibrates before fit when calibration is stale
    calls = _frame_stubs(monkeypatch, tmp_path, cal_stale="cal missing", stale="model missing")
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--test"])
    assert res.exit_code == 0, res.output
    assert calls.index("calibrate_model") < calls.index("fit") < calls.index("score_test")

    # --dev calibrates when dev_logits_stale reports stale/mismatched, skips fit, and scores dev
    calls = _frame_stubs(monkeypatch, tmp_path, dev_stale="dev_logits digest mismatch", stale="model.json is missing")
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--dev"])
    assert res.exit_code == 0, res.output
    assert "calibrate_model" in calls and "fit" not in calls and "score_dev" in calls

    # When dev_logits_stale is None, --dev skips calibrate_model and fit
    calls = _frame_stubs(monkeypatch, tmp_path, dev_stale=None, stale="model.json is missing")
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--dev"])
    assert res.exit_code == 0, res.output
    assert "calibrate_model" not in calls and "fit" not in calls and "score_dev" in calls


def test_cli_frame_predict_only_refuses_a_stale_model_before_any_gpu_work(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from sfzmaps import cli
    from sfzmaps.frame import run as fr

    calls = _frame_stubs(monkeypatch, tmp_path, stale="the training sheets changed")
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--predict-only"])
    assert res.exit_code == 1 and "the training sheets changed" in res.output and "sfzmaps frame" in res.output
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
    assert res.exit_code == 2 and calls == []   # never a fit for some series
    calls = _frame_stubs(monkeypatch, tmp_path, stale="the pages changed since the fit")
    monkeypatch.setattr(fr, "predict_series", real)
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--predict-only", "--series", "1921"])
    assert res.exit_code == 1 and "sfzmaps build --force frame-model" in res.output
    assert calls == ["check_disk", "calibration_stale", "model_stale"]

    # When calibration itself is stale, predict_series directs the user to frame-calibrate
    calls = _frame_stubs(monkeypatch, tmp_path, cal_stale="calibration missing")
    monkeypatch.setattr(fr, "predict_series", real)
    res = CliRunner().invoke(cli.app, ["frame", "--device", "cpu", "--predict-only", "--series", "1921"])
    assert res.exit_code == 1 and "frame-calibrate" in res.output

def _publish_spies(monkeypatch, calls, fail_paper=False, fail_review=False):
    """The writes a publish makes, recorded in order: each layer (series, scores, paper, min_zoom, max_zoom), the
    manifest (series, scores, tile report) and the review page (series); and runner._warp_checked failing."""
    from sfzmaps import manifest, reviewpage, stitch, tiles

    scores = {"s1": "score"}
    report = tiles.TileReport(3, {11: 3})
    monkeypatch.setattr(stitch, "load_scores", lambda s: scores)

    def layer(series, scores=None, *, paper=False, min_zoom=None, max_zoom=None, force=False, map_type=None):
        if paper and fail_paper:
            raise RuntimeError(f"no warped sheets for series {series}")
        if map_type is None:
            calls.append(("layer", series, scores, paper, min_zoom, max_zoom))
        else:
            calls.append(("layer", series, scores, paper, min_zoom, max_zoom, map_type))
        return Path(f"{series}.pmtiles"), report, True

    def review(series):
        if fail_review:
            raise OSError("no ogr2ogr")
        calls.append(("review", series))
        return Path("review.html")
    monkeypatch.setattr(stitch, "publish_layer", layer)
    monkeypatch.setattr(manifest, "write", lambda s, sc, r: calls.append(("manifest", s, sc, r)) or Path("m.json"))
    monkeypatch.setattr(reviewpage, "write", review)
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
                     ("review", "1921"), ("layer", "1921", scores, True, 11, 17)]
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


def test_run_publishes_known_series_only_through_their_publish_stage(monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps import cli, pages

    monkeypatch.setattr(pages, "discover", lambda: [Page(s, "s1", Path("x"), None) for s in ("1921", "custom")])
    ran, published = [], []
    monkeypatch.setattr(runner, "run_series", lambda s, **k: ran.append(s) or {})
    monkeypatch.setattr(cli, "_publish", lambda s, *a, **k: published.append(s))
    res = CliRunner().invoke(cli.app, ["run", "--year", "1921", "--no-publish"])     # the edition's command
    assert res.exit_code == 0, res.output
    assert ran == ["1921"] and published == []
    # named without --no-publish: refused before running anything, naming the stage
    res = CliRunner().invoke(cli.app, ["run", "--year", "1921"])
    assert res.exit_code == 2 and ran == ["1921"]
    # a partial run publishes nothing anyway: allowed
    res = CliRunner().invoke(cli.app, ["run", "--year", "1921", "--sheet", "s1"])
    assert res.exit_code == 0 and ran == ["1921", "1921"] and published == []
    # --all: every series run, known series left to publish-<S>, synthetic/custom series published
    res = CliRunner().invoke(cli.app, ["run", "--all"])
    assert res.exit_code == 0, res.output
    assert sorted(ran[-2:]) == ["1921", "custom"] and published == ["custom"]
    assert "1921: not published (1921 is placed by the stitch" in res.output


def test_districts_without_the_review_page(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from sfzmaps import cli, reviewpage
    from sfzmaps.districts import assemble

    ran, written = [], []
    monkeypatch.setattr(assemble, "republish", lambda s, **k: ran.append(s) or tmp_path)
    monkeypatch.setattr(reviewpage, "write", lambda s: written.append(s) or tmp_path / "review.html")
    res = CliRunner().invoke(cli.app, ["districts", "--series", "1921", "--no-review-page"])
    assert res.exit_code == 0, res.output
    assert ran == ["1921"] and written == []
    res = CliRunner().invoke(cli.app, ["districts", "--series", "1921"])
    assert res.exit_code == 0 and written == ["1921"]
