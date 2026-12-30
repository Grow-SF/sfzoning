import json

from sfzmaps import fresh


def test_versions_are_part_of_the_fingerprint_only_when_given(tmp_path):
    src, out = tmp_path / "in.txt", tmp_path / "out.txt"
    src.write_text("a")
    out.write_text("made")
    fresh.record(out, [src])
    assert set(json.loads(fresh.sidecar(out).read_text())) == {"version", "inputs"}    # sidecars made before
    assert fresh.is_fresh(out, [src])
    fresh.record(out, [src], versions={"torch": "2.15.0"})
    assert fresh.is_fresh(out, [src], versions={"torch": "2.15.0"})
    assert not fresh.is_fresh(out, [src], versions={"torch": "2.16.0"})
    assert not fresh.is_fresh(out, [src])


def test_import_memo_invalidates_on_edit_and_respects_new_modules(tmp_path, monkeypatch):
    pkg = tmp_path / "sfzmaps"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    a = pkg / "mod_a.py"
    a.write_text("import os\n")
    monkeypatch.setattr(fresh, "_PKG_DIR", pkg)
    fresh._import_memo.clear()

    assert fresh._imports("sfzmaps.mod_a", a) == set()
    # Adding mod_b after caching mod_a that imports mod_b: cache re-filters against live module_file
    a.write_text("from sfzmaps import mod_b\n")
    assert fresh._imports("sfzmaps.mod_a", a) == {"sfzmaps"}
    (pkg / "mod_b.py").write_text("x = 1\n")
    assert fresh._imports("sfzmaps.mod_a", a) == {"sfzmaps", "sfzmaps.mod_b"}
