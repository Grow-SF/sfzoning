"""Tests for `sfzmaps.runner` (per-sheet `render` stage)."""
from __future__ import annotations

from pathlib import Path

import pytest

from sfzmaps import config, pages, runner
from sfzmaps.pages import Page


def _page(tmp_path: Path, series: str = "1948", sheet_id: str = "1") -> Page:
    src = tmp_path / f"{sheet_id}.jpg"
    src.write_bytes(b"fake-scan")
    return Page(series=series, sheet_id=sheet_id, source=src, page_index=None)


def test_run_sheet_renders_and_skips_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")
    p = _page(tmp_path)
    renders = []

    def fake_render(page, out, force=False):
        renders.append(page.sheet_id)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"PNG-BYTES")

    monkeypatch.setattr(pages, "render", fake_render)

    assert runner.run_sheet(p) == "render"
    assert renders == ["1"]
    assert runner.run_sheet(p) == "render"
    assert renders == ["1"]
    p.source.write_bytes(b"fake-scan-v2")
    assert runner.run_sheet(p) == "render"
    assert len(renders) == 2
    assert runner.run_sheet(p, until="render", force=True) == "render"
    assert len(renders) == 3
    with pytest.raises(ValueError, match="unknown stage"):
        runner.run_sheet(p, until="warp")


def test_run_series_logs_sheet_error_and_continues(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from sfzmaps import cli
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")
    p1, p2 = _page(tmp_path, sheet_id="1"), _page(tmp_path, sheet_id="2")

    def fake_run(page, **kw):
        if page.sheet_id == "1":
            raise RuntimeError("corrupt pdf")
        return "render"

    monkeypatch.setattr(runner, "run_sheet", fake_run)
    res = runner.run_series("1948", pages_list=[p1, p2])
    assert res["1"].startswith("error: RuntimeError: corrupt pdf")
    assert res["2"] == "render"
    assert list((tmp_path / "out").glob("run-*.log"))
    monkeypatch.setattr(pages, "discover", lambda: [p1, p2])
    r = CliRunner().invoke(cli.app, ["run", "--year", "1948", "--no-publish"])
    assert r.exit_code == 1 and "corrupt pdf" in r.output
