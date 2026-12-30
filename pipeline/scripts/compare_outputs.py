"""Compare one stage's outputs in two checkouts, each stage held to its own epsilon (fresh_clone_check.sh).

    uv run python scripts/compare_outputs.py STAGE NEW_PIPELINE_DIR REF_PIPELINE_DIR
    uv run python scripts/compare_outputs.py --use-reference STAGE NEW_PIPELINE_DIR REF_PIPELINE_DIR

NEW and REF are `pipeline/` folders. Prints `STAGE: identical | within epsilon | differs`, then the first
differences; exits 1 only for `differs`. With --use-reference, replaces NEW's outputs of STAGE with a copy of REF's
(after the comparison, so the stages after it run on the reference's inputs); exits 2 if REF has none.

Rules:
  * every file is compared byte for byte; if the bytes differ, an .npz is compared by its arrays' content, a
    .parquet by pandas `equals`, a .png by its decoded pixels (equal content still counts as identical);
  * neural model stages (`zonereader-boundary`, `zonereader-inknet`, `zonereader-codenet`): `.pt` checkpoints and
    `training.json` must be present and non-empty on both sides (weights and stochastic training metrics aren't
    byte-compared; downstream stages verify behavior);
  * `summary.json` in `zonereader-codenet-score-2000-digital-zoning` ignores wall-clock `"seconds"` while requiring
    all other keys to match exactly.
"""
from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

IGNORED = {".DS_Store"}

STAGE_DIRS = {
    "warp-2000-digital-zoning": "data/warp/2000-digital-zoning",
    "zonereader-page-2000-digital-zoning": "data/zonereader/2000-digital-zoning/page",
    "zonereader-lots-2000-digital-zoning": "data/zonereader/2000-digital-zoning/lots",
    "zonereader-boundary": "data/zonereader/boundary",
    "zonereader-inknet": "data/zonereader/inknet",
    "zonereader-codenet": "data/zonereader/codenet",
    "zonereader-codenet-score-2000-digital-zoning": "data/zonereader/2000-digital-zoning/codenet",
    "zonereader-walls-2000-digital-zoning": "data/zonereader/2000-digital-zoning/walls",
    "zonereader-assemble-2000-digital-zoning": "data/zonereader/2000-digital-zoning/assemble",
}
# Additional output folders written by multi-output stages (also compared and copied by --use-reference)
EXTRA_STAGE_DIRS = {
    "zonereader-codenet-score-2000-digital-zoning": ("data/zonereader/2000-digital-zoning/prints",),
}
# what each stage must have made, on both sides (patterns under its folder): a pass needs these present
REQUIRED = {
    "warp-2000-digital-zoning": ["*/transform.json", "*/warped.tif"],
    "zonereader-page-2000-digital-zoning": ["ink.png", "sheets.png", "frames.json"],
    "zonereader-lots-2000-digital-zoning": ["lots.npz", "table.parquet"],
    "zonereader-boundary": ["boundary_*.pt", "training.json"],
    "zonereader-inknet": ["inknet.pt", "training.json"],
    "zonereader-codenet": ["codenet_*.pt", "training.json"],
    "zonereader-codenet-score-2000-digital-zoning": ["scores.npz", "summary.json"],
    "zonereader-walls-2000-digital-zoning": ["walls_*.npz"],
    "zonereader-assemble-2000-digital-zoning": ["runs/final.npz", "report.json"],
}
EXTRA_REQUIRED = {
    "data/zonereader/2000-digital-zoning/prints": ["prints.parquet", "summary.json"],
}
MODEL_STAGES = {"zonereader-boundary", "zonereader-inknet", "zonereader-codenet"}
SUMMARY_TIME_STAGES = {"zonereader-codenet-score-2000-digital-zoning"}


@dataclass
class Result:
    identical: int = 0
    within: int = 0
    differs: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "differs" if self.differs else ("within epsilon" if self.within else "identical")


def _npz_diff(new: Path, ref: Path) -> str | None:
    with np.load(new, allow_pickle=True) as a, np.load(ref, allow_pickle=True) as b:
        if sorted(a.files) != sorted(b.files):
            return f"arrays differ: {sorted(set(a.files) ^ set(b.files))}"
        for k in sorted(a.files):
            x, y = a[k], b[k]
            if x.shape != y.shape or x.dtype != y.dtype:
                return f"array {k}: {x.dtype}{x.shape} vs {y.dtype}{y.shape}"
            same = np.array_equal(x, y, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y)
            if not same:
                return f"array {k} differs"
    return None


def _png(path: Path) -> np.ndarray:
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read {path}")
    return img


def compare_file(rel: Path, new: Path, ref: Path, stage: str) -> tuple[str, str]:
    """('identical' | 'within' | 'differs', what differs)."""
    if new.read_bytes() == ref.read_bytes():
        return "identical", ""
    suf = rel.suffix
    if suf == ".npz":
        d = _npz_diff(new, ref)
        return ("identical", "") if d is None else ("differs", d)
    if suf == ".parquet":
        import pandas as pd
        same = pd.read_parquet(new).equals(pd.read_parquet(ref))
        return ("identical", "") if same else ("differs", "table differs")
    if stage in MODEL_STAGES and suf == ".pt":
        if new.stat().st_size > 0 and ref.stat().st_size > 0:
            return "within", "weights not byte-compared"
        return "differs", f"empty {rel.name}"
    if stage in MODEL_STAGES and rel.name == "training.json":
        try:
            a, b = json.loads(new.read_text()), json.loads(ref.read_text())
        except Exception as e:
            return "differs", f"invalid json: {e}"
        if isinstance(a, dict) and isinstance(b, dict) and a and b:
            return "within", "training metrics not byte-compared"
        return "differs", f"empty {rel.name}"
    if stage in SUMMARY_TIME_STAGES and rel.name == "summary.json":
        try:
            a, b = json.loads(new.read_text()), json.loads(ref.read_text())
        except Exception as e:
            return "differs", f"invalid json: {e}"
        if isinstance(a, dict) and isinstance(b, dict):
            a_clean = {k: v for k, v in a.items() if k != "seconds"}
            b_clean = {k: v for k, v in b.items() if k != "seconds"}
            if a_clean == b_clean:
                return "within", "differs only in wall-clock seconds"
        return "differs", "summary differs"
    if suf == ".png":
        a, b = _png(new), _png(ref)
        if a.shape != b.shape:
            return "differs", f"shape {a.shape} vs {b.shape}"
        if a.dtype != np.uint8 or b.dtype != np.uint8:
            return "differs", f"dtype {a.dtype} vs {b.dtype}, not uint8"
        worst = int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max()) if a.size else 0
        if worst == 0:
            return "identical", ""
        return "differs", f"max diff {worst} counts"
    return "differs", "bytes differ"


def _files(root: Path, stage: str) -> dict[Path, Path]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name not in IGNORED and "__pycache__" not in p.parts:
            rel = p.relative_to(root)
            out[rel] = p
    return out


def _stage_dirs(stage: str) -> tuple[str, ...]:
    return (STAGE_DIRS[stage], *EXTRA_STAGE_DIRS.get(stage, ()))


def _compare_dir(
    sub: str,
    required: list[str],
    stage: str,
    new_pipeline: Path,
    ref_pipeline: Path,
    res: Result,
    prefix: str = "",
) -> None:
    new_root, ref_root = Path(new_pipeline) / sub, Path(ref_pipeline) / sub
    if not new_root.is_dir():
        res.differs.append(f"{new_root} was not made")
        return
    if not ref_root.is_dir():
        res.differs.append(f"{ref_root} is missing (nothing to compare with)")
        return
    new, ref = _files(new_root, stage), _files(ref_root, stage)
    for pat in required:
        for side, files in (("made", new), ("reference", ref)):
            if not any(r.match(pat) for r in files):
                res.differs.append(f"no {prefix}{pat} in the {side} outputs")
    if not set(new) & set(ref):
        res.differs.append("no files compared")
    for rel in sorted(set(ref) - set(new)):
        res.differs.append(f"{prefix}{rel}: not made")
    for rel in sorted(set(new) - set(ref)):
        res.differs.append(f"{prefix}{rel}: not in the reference")
    for rel in sorted(set(new) & set(ref)):
        kind, what = compare_file(rel, new[rel], ref[rel], stage)
        if kind == "identical":
            res.identical += 1
        elif kind == "within":
            res.within += 1
        else:
            res.differs.append(f"{prefix}{rel}: {what}")


def compare_stage(stage: str, new_pipeline: Path, ref_pipeline: Path) -> Result:
    res = Result()
    _compare_dir(STAGE_DIRS[stage], REQUIRED[stage], stage, new_pipeline, ref_pipeline, res)
    for extra in EXTRA_STAGE_DIRS.get(stage, ()):
        _compare_dir(
            extra, EXTRA_REQUIRED.get(extra, []), stage, new_pipeline, ref_pipeline, res,
            prefix=f"{Path(extra).name}/",
        )
    return res


def use_reference(stage: str, new_pipeline: Path, ref_pipeline: Path) -> Path:
    """Put the reference's outputs of `stage` in the place of the new checkout's (those deleted first, nothing of them
    left), so that every later stage runs on the inputs the reference's own run of it had: each stage is held to its
    own epsilon, never to the epsilons of the stages above it as well.  Returns the new checkout's primary folder."""
    dirs = _stage_dirs(stage)
    for sub in dirs:
        src = Path(ref_pipeline) / sub
        if not src.is_dir():
            raise FileNotFoundError(f"{src} is missing: no reference outputs of {stage} to use")
    primary_dst = Path(new_pipeline) / dirs[0]
    for sub in dirs:
        src, dst = Path(ref_pipeline) / sub, Path(new_pipeline) / sub
        shutil.rmtree(dst, ignore_errors=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, symlinks=True)
    return primary_dst


def main(argv: list[str]) -> int:
    if len(argv) == 4 and argv[0] == "--use-reference" and argv[1] in STAGE_DIRS:
        try:
            dst = use_reference(argv[1], Path(argv[2]), Path(argv[3]))
        except FileNotFoundError as e:
            print(f"{argv[1]}: {e}")
            return 2
        print(f"{argv[1]}: the reference's outputs copied into {dst} (the stages after it read them)")
        return 0
    if len(argv) != 3 or argv[0] not in STAGE_DIRS:
        print(__doc__)
        print("stages:", " ".join(STAGE_DIRS))
        return 2
    res = compare_stage(argv[0], Path(argv[1]), Path(argv[2]))
    print(f"{argv[0]}: {res.status} ({res.identical} identical, {res.within} within epsilon, "
          f"{len(res.differs)} differ)")
    for d in res.differs[:10]:
        print(f"    {d}")
    if len(res.differs) > 10:
        print(f"    ... and {len(res.differs) - 10} more")
    return 1 if res.differs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
