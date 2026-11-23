"""The rules every module of sfzmaps.place keeps (issue #69 plan, global constraints):

* no hand-picked setting: each module-level constant names its source in a comment beside it or just above it;
* a clean break from the old placement: no module reads the rough fit, refine, the seeds or reviews, or data/work's
  transform, except the modules that measure against today's placement or report it."""
import ast
import io
import re
import tokenize
from pathlib import Path

import sfzmaps.place

PLACE = Path(sfzmaps.place.__file__).parent
TAGS = ("# measured: M0 ", "# fitted", "# engineering: ", "# measure-definition: ")
REFERENCE_MODULES = {"measures.py", "m0.py", "report.py"}
OLD_INPUTS = ("rough.json", "blocks_px", "refine.json", "refine_raw", "seeds", "reviews")
CONSTANT = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _modules():
    return sorted(PLACE.glob("*.py"))


def _comments(src: str) -> dict[int, str]:
    return {t.start[0]: t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
            if t.type == tokenize.COMMENT}


def _untagged(path: Path) -> list[str]:
    src = path.read_text()
    lines = src.splitlines()
    comments = _comments(src)
    bad = []
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        names = [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name) and CONSTANT.match(n.id)]
        if not names:
            continue
        near = [comments[i] for i in range(node.lineno, node.end_lineno + 1) if i in comments]
        i = node.lineno - 1                                  # the comment-only lines just above
        while i >= 1 and lines[i - 1].lstrip().startswith("#"):
            near.append(comments[i])
            i -= 1
        if not any(c.startswith(TAGS) for c in near):
            bad.append(f"{path.name}:{node.lineno} {', '.join(names)}")
    return bad


def test_every_constant_names_its_source():
    mods = _modules()
    assert any(m.name == "measures.py" for m in mods)
    bad = [b for m in mods for b in _untagged(m)]
    assert not bad, f"constants without a source tag {TAGS}: {bad}"


def test_no_old_placement_inputs():
    bad = []
    for m in _modules():
        if m.name in REFERENCE_MODULES:
            continue
        src = m.read_text()
        bad += [f"{m.name}: {s}" for s in OLD_INPUTS if s in src]
        if "transform.json" in src and "WORK_DIR" in src:
            bad.append(f"{m.name}: data/work transform.json")
    assert not bad, f"modules naming the old placement's inputs: {bad}"
