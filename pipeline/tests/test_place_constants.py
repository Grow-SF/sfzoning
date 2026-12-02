"""The rule every module of sfzmaps.place keeps: no hand-picked setting. Each module-level constant that holds a
typed number names its source in a comment beside it or just above it, with one of `TAGS`. Constants with no typed
number in them (names, keys, file names, paths, messages) are not settings and need no tag.

`# inherited: <where from>` marks a number carried unchanged from the approved spike that can decide a result and is
to be replaced by a measured value; `INHERITED` lists them all, so adding one is a deliberate act. A constant tagged
`# engineering: ` whose comments call it inherited fails: the tag must say it."""
import ast
import io
import re
import tokenize
from pathlib import Path

import sfzmaps.place

PLACE = Path(sfzmaps.place.__file__).parent
INHERITED_TAG = "# inherited: "
ENGINEERING_TAG = "# engineering: "
TAGS = ("# measured: M0 ", "# fitted", ENGINEERING_TAG, "# measure-definition: ", INHERITED_TAG)
CONSTANT = re.compile(r"^[A-Z][A-Z0-9_]*$")
INHERITED = {
    "fingerprint.py": {"RING_K", "BIN_FT", "N_PEAKS", "MAX_ITER", "MAX_ROUNDS", "MAX_SIDE", "MAP_FT", "D_THETA", "D_RHO",
                       "SPACING_FT"},
    "reference.py": {"ALLOWANCE_SHEETS", "SAMPLE_FT", "JOIN_LOG_PLUS_FT", "SPLIT_LOG_PLUS_FT", "REAL_CHANCE", "CODE_M",
                     "BOOT", "MAX_CODES", "R_BINS", "CODES_PER_BAND", "MEDIAN_INTERVAL_FT", "MIN_CELL", "TABLE_SEED",
                     "EM_ROUNDS", "EM_SIGMA_TOL", "EM_SHARE_TOL", "FD3_START_Q", "FD3_START_W",
                     "TWO_RAYLEIGH_START_Q", "TWO_RAYLEIGH_START_B"},
    "rough.py": {"CANDIDATES", "MIN_PAIRS", "BUDGET", "EM_TOL"},
}


def _modules():
    return sorted(PLACE.glob("*.py"))


def _comments(src: str) -> dict[int, str]:
    return {t.start[0]: t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
            if t.type == tokenize.COMMENT}


def _holds_a_number(value: ast.AST | None) -> bool:
    """a typed number anywhere in the value (True and False are not numbers here)"""
    return value is not None and any(isinstance(n, ast.Constant) and isinstance(n.value, (int, float, complex))
                                     and not isinstance(n.value, bool) for n in ast.walk(value))


def _constants(path: Path):
    """(line, names, the comments beside or just above, whether it holds a typed number) per module-level constant"""
    src = path.read_text()
    lines = src.splitlines()
    comments = _comments(src)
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
        yield node.lineno, names, near, _holds_a_number(node.value)


def _untagged(path: Path) -> list[str]:
    return [f"{path.name}:{line} {', '.join(names)}" for line, names, near, number in _constants(path)
            if number and not any(c.startswith(TAGS) for c in near)]


def _inherited(path: Path) -> set[str]:
    return {n for _, names, near, _ in _constants(path) if any(c.startswith(INHERITED_TAG) for c in near)
            for n in names}


def test_every_constant_names_its_source():
    mods = _modules()
    assert any(m.name == "finefit.py" for m in mods)
    bad = [b for m in mods for b in _untagged(m)]
    assert not bad, f"constants without a source tag {TAGS}: {bad}"


def _engineering_but_inherited(path: Path) -> list[str]:
    """constants tagged `engineering:` whose comment also calls them inherited (the tag must say so)"""
    return [f"{path.name}:{line} {', '.join(names)}" for line, names, near, _ in _constants(path)
            if any(c.startswith(ENGINEERING_TAG) for c in near) and any("inherited" in c.lower() for c in near)]


def test_no_inherited_number_hides_under_an_engineering_tag():
    bad = [b for m in _modules() for b in _engineering_but_inherited(m)]
    assert not bad, f"tagged {ENGINEERING_TAG!r} but called inherited (tag them {INHERITED_TAG!r}): {bad}"


def test_the_inherited_numbers_are_the_listed_ones():
    found = {m.name: _inherited(m) for m in _modules()}
    assert {k: v for k, v in found.items() if v} == INHERITED
