"""Tests for `sfzmaps.runner` (per-sheet `render` and `classify` stages)."""
from __future__ import annotations

import os
from pathlib import Path

from sfzmaps import answers, config, pages, reading, runner
from sfzmaps.pages import Page
from sfzmaps.reading import PageInfo


def _page(tmp_path: Path, series: str = "1948", sheet_id: str = "1") -> Page:
    src = tmp_path / f"{sheet_id}.jpg"
    src.write_bytes(b"fake-scan")
    return Page(series=series, sheet_id=sheet_id, source=src, page_index=None)


def test_run_sheet_renders_classifies_and_skips_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(answers, "covered", lambda p: (p.parent / (p.name + ".answers")).exists())
    p = _page(tmp_path)
    renders, classifies = [], []

    def fake_render(page, out, force=False):
        renders.append(page.sheet_id)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"PNG-BYTES")

    def fake_classify(png):
        classifies.append(png.name)
        return PageInfo(kind="map", sheet_number="1", notes="", mask_boxes=[])

    monkeypatch.setattr(pages, "render", fake_render)
    monkeypatch.setattr(reading, "classify_page", fake_classify)

    # First run renders + classifies
    assert runner.run_sheet(p) == "map"
    assert renders == ["1"] and classifies == ["page.png"]
    # Second run skips both (fresh)
    assert runner.run_sheet(p) == "map"
    assert renders == ["1"] and classifies == ["page.png"]
    # Touching source re-renders identical bytes -> classify skips via page_sha256
    os.utime(p.source, None)
    p.source.write_bytes(b"fake-scan-v2")
    assert runner.run_sheet(p) == "map"
    assert len(renders) == 2 and len(classifies) == 1
    # --until render stops before classify
    assert runner.run_sheet(p, until="render", force=True) == "render"
    assert len(renders) == 3 and len(classifies) == 1
    # Invalid until raises ValueError
    import pytest
    with pytest.raises(ValueError, match="unknown stage"):
        runner.run_sheet(p, until="warp")
    # Legacy error score.json is cleared once the sheet succeeds
    sj = tmp_path / "work" / "1948" / "1" / "score.json"
    sj.write_text('{"reason": "error: old crash"}')
    assert runner.run_sheet(p) == "map"
    assert not sj.exists()


def test_run_series_logs_sheet_error_and_continues(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from sfzmaps import cli
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")
    p1, p2 = _page(tmp_path, sheet_id="1"), _page(tmp_path, sheet_id="2")

    def fake_run(page, **kw):
        if page.sheet_id == "1":
            raise RuntimeError("corrupt pdf")
        return "map"

    monkeypatch.setattr(runner, "run_sheet", fake_run)
    res = runner.run_series("1948", pages_list=[p1, p2])
    assert res["1"].startswith("error: RuntimeError: corrupt pdf")
    assert res["2"] == "map"
    assert list((tmp_path / "out").glob("run-*.log"))
    # CLI run exits non-zero when any sheet fails
    monkeypatch.setattr(pages, "discover", lambda: [p1, p2])
    r = CliRunner().invoke(cli.app, ["run", "--year", "1948", "--no-publish"])
    assert r.exit_code == 1 and "corrupt pdf" in r.output
