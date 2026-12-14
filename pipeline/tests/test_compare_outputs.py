"""The fresh-clone check's comparison rules, on tiny fixtures (CPU only)."""
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "compare_outputs", Path(__file__).parents[1] / "scripts" / "compare_outputs.py")
co = importlib.util.module_from_spec(_spec)
sys.modules["compare_outputs"] = co
_spec.loader.exec_module(co)


def _write(root, stage, rel, make):
    p = root / co.STAGE_DIRS[stage] / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    make(p)


def _fill(tmp_path, stage):
    """The stage's required files, the same on both sides, so only the file under test can differ."""
    for side in ("new", "ref"):
        for pat in co.REQUIRED[stage]:
            _write(tmp_path / side, stage, pat.replace("*", "filler"), lambda p: p.write_bytes(b"same"))


def _both(tmp_path, stage, rel, make_new, make_ref, fill=True):
    if fill:
        _fill(tmp_path, stage)
    _write(tmp_path / "new", stage, rel, make_new)
    _write(tmp_path / "ref", stage, rel, make_ref)
    return co.compare_stage(stage, tmp_path / "new", tmp_path / "ref")


def _png(arr):
    return lambda p: cv2.imwrite(str(p), np.array(arr, dtype=np.uint8))


def _json(d):
    return lambda p: p.write_text(json.dumps(d))


def test_stage_dirs_match_build_stages():
    from sfzmaps import build

    stages = build.stages()
    for name, folder in co.STAGE_DIRS.items():
        assert name in stages, f"{name} missing from build.stages()"
        assert folder in stages[name].writes, f"{name}: {folder!r} not in {stages[name].writes}"


def test_equal_content_npz_with_different_bytes_is_identical(tmp_path):
    def a(p):
        np.savez(p, x=np.arange(5), y=np.array([1.0, np.nan]))

    def b(p):
        np.savez_compressed(p, x=np.arange(5), y=np.array([1.0, np.nan]))
    assert _both(tmp_path, "zonereader-lots-2000-digital-zoning", "lots.npz", a, b).status == "identical"


def test_changed_npz_array_differs(tmp_path):
    r = _both(tmp_path, "zonereader-lots-2000-digital-zoning", "lots.npz", lambda p: np.savez(p, x=np.arange(5)),
              lambda p: np.savez(p, x=np.arange(5) + (np.arange(5) == 3)))
    assert r.status == "differs" and "array x" in r.differs[0]


def test_parquet_compared_by_content(tmp_path):
    df = pd.DataFrame({"a": [1, 2]})
    same = _both(tmp_path, "zonereader-prints-2000-digital-zoning", "p.parquet",
                 lambda p: df.to_parquet(p), lambda p: df.to_parquet(p))
    assert same.status == "identical"
    r = _both(tmp_path / "x", "zonereader-prints-2000-digital-zoning", "p.parquet", lambda p: df.to_parquet(p),
              lambda p: df.assign(a=[1, 3]).to_parquet(p))
    assert r.status == "differs"


def test_png_in_an_exact_stage_must_match(tmp_path):
    assert _both(tmp_path, "zonereader-page-2000-digital-zoning", "ink.png",
                 _png([[0, 255]]), _png([[1, 255]])).status == "differs"


def test_model_file_weights_are_within_epsilon_when_nonempty_and_empty_differs(tmp_path):
    r = _both(tmp_path, "zonereader-boundary", "boundary_nw.pt",
              lambda p: p.write_bytes(b"a"), lambda p: p.write_bytes(b"b"))
    assert r.status == "within epsilon" and r.within == 1
    empty = _both(tmp_path / "x", "zonereader-boundary", "boundary_nw.pt",
                  lambda p: p.write_bytes(b""), lambda p: p.write_bytes(b"b"))
    assert empty.status == "differs"


def test_empty_stage_folders_differ(tmp_path):
    stage = "zonereader-walls-2000-digital-zoning"
    for side in ("new", "ref"):
        (tmp_path / side / co.STAGE_DIRS[stage]).mkdir(parents=True)
    r = co.compare_stage(stage, tmp_path / "new", tmp_path / "ref")
    assert r.status == "differs" and "no files compared" in r.differs


def test_a_required_output_missing_on_one_side_differs(tmp_path):
    stage = "zonereader-lots-2000-digital-zoning"
    _fill(tmp_path, stage)
    (tmp_path / "ref" / co.STAGE_DIRS[stage] / "table.parquet").unlink()
    r = co.compare_stage(stage, tmp_path / "new", tmp_path / "ref")
    assert r.status == "differs" and any("table.parquet" in d for d in r.differs)


def test_walls_evaluation_json_within_one_percent(tmp_path):
    stage = "zonereader-walls-2000-digital-zoning"
    ok = _both(tmp_path, stage, "evaluation.json",
               _json({"loss": 0.1000, "n": 5}), _json({"loss": 0.1004, "n": 5}))
    assert ok.status == "within epsilon"
    bad = _both(tmp_path / "x", stage, "evaluation.json",
                _json({"loss": 0.08}), _json({"loss": 0.10}))
    assert bad.status == "differs"
    # boundary stage training.json is also within 1% tolerance (matches non-exact .pt weights)
    own = _both(tmp_path / "y", "zonereader-boundary", "training.json",
                _json({"loss": 0.1000}), _json({"loss": 0.1004}))
    assert own.status == "within epsilon"
    own_bad = _both(tmp_path / "z", "zonereader-boundary", "training.json",
                    _json({"loss": 0.08}), _json({"loss": 0.10}))
    assert own_bad.status == "differs"


def test_json_of_an_exact_stage_is_byte_exact(tmp_path):
    assert _both(tmp_path, "zonereader-solve-2000-digital-zoning", "r.json",
                 _json({"a": 1.0}), _json({"a": 1.0000001})).status == "differs"


def test_missing_and_extra_files_differ(tmp_path):
    stage = "zonereader-page-2000-digital-zoning"
    _fill(tmp_path, stage)
    _write(tmp_path / "new", stage, "only_new.txt", lambda p: p.write_text("x"))
    _write(tmp_path / "ref", stage, "only_ref.txt", lambda p: p.write_text("x"))
    assert len(co.compare_stage(stage, tmp_path / "new", tmp_path / "ref").differs) == 2


def test_after_a_stage_is_compared_the_references_outputs_replace_the_clones(tmp_path, capsys):
    stage = "zonereader-walls-2000-digital-zoning"
    _fill(tmp_path, stage)
    _write(tmp_path / "new", stage, "evaluation.json", _json({"loss": 0.12}))
    _write(tmp_path / "new", stage, "extra.json", _json({"x": 1}))
    _write(tmp_path / "ref", stage, "evaluation.json", _json({"loss": 0.10}))
    assert co.compare_stage(stage, tmp_path / "new", tmp_path / "ref").status == "differs"
    assert co.main(["--use-reference", stage, str(tmp_path / "new"), str(tmp_path / "ref")]) == 0
    assert "copied" in capsys.readouterr().out
    new, ref = (tmp_path / side / co.STAGE_DIRS[stage] for side in ("new", "ref"))
    assert {p.relative_to(new): p.read_bytes() for p in new.rglob("*") if p.is_file()} == {
        p.relative_to(ref): p.read_bytes() for p in ref.rglob("*") if p.is_file()}
    assert co.compare_stage(stage, tmp_path / "new", tmp_path / "ref").status == "identical"
    # no reference outputs to use: refused, and the clone's left as they are
    assert co.main(["--use-reference", "zonereader-page-2000-digital-zoning",
                    str(tmp_path / "new"), str(tmp_path / "ref")]) == 2
