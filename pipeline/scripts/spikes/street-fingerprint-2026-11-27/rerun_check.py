"""SPIKE (2026-11-27): prove a rerun of a series moved nothing, against a snapshot of the earlier run's outputs.

A change that should only tidy how agree_series.py writes, or only add fields to what it records, must leave every
placement where it was.  This compares the live outputs under data/place/street-fingerprint/ with a snapshot folder
holding the same layout: every placed_tiled/ and placed_agree/ transform byte for byte (and the same sheets), and, for
a transform that differs, the largest move of any of its old control points under the new placement (world ft); the
record agree/<series>_agree.json value for value, with no new key, where each tie may carry only the named added
fields beyond its old ones; and with --pictures every stitched picture and seam picture of the snapshot byte for
byte, and each stitched picture's sidecar on the snapshot's own keys (a sidecar may gain only grid_error_px, and
an empty stale record where the snapshot has none, which is named in the printout: same_sidecar).  A check that
would compare nothing (no sheets, pictures or sidecars in the snapshot) and a missing record count as differences,
so a wrong snapshot path cannot pass.  It refuses to start while the live set is cut short mid-write
(series_set.whole_set).  Prints one line per check, or every difference, and exits 1 when there is any.

usage: rerun_check.py SERIES SNAPSHOT [--pictures]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
from series_set import FOLDERS, whole_set  # noqa: E402
from sfzmaps.transform import SheetTransform  # noqa: E402

ADDED_TIE_FIELDS = {"today_a", "today_b"}
ADDED_SIDECAR_FIELDS = {"grid_error_px"}


def same_sidecar(old: dict, new: dict, where: str) -> tuple[list[str], list[str], list[str]]:
    """(differences, notes, the new keys accepted, sorted) between a snapshot's stitched sidecar and the live one:
    every old key must hold an equal value; a new key is a difference unless it is in ADDED_SIDECAR_FIELDS, or it is
    "stale" holding {} (an older stitch.py wrote no stale record where today's writes an empty one: nothing stale),
    which is accepted and named in a note.  A new stale record that names any sheet is a difference, given with its
    content: a picture drawn from an out-of-date placement."""
    diffs = [f"pictures: {where} {k} missing" for k in old if k not in new]
    diffs += [f"pictures: {where} {k} differs" for k in old if k in new and new[k] != old[k]]
    notes, added = [], sorted(k for k in new if k not in old and k in ADDED_SIDECAR_FIELDS)
    for k in (k for k in new if k not in old and k not in ADDED_SIDECAR_FIELDS):
        if k == "stale" and new[k] == {}:
            notes.append(f"pictures: {where} stale: {{}} where the snapshot has no such key (nothing stale)")
            added.append(k)
        elif k == "stale":
            diffs.append(f"pictures: {where} stale is new: {json.dumps(new[k])}")
        else:
            diffs.append(f"pictures: {where} {k} is new")
    return diffs, notes, sorted(added)


def pictures_line(n: int, m: int, added: list[str]) -> str:
    """The printout's line when the pictures and sidecars match: n pictures, m sidecars, and the new sidecar keys
    that were found and accepted (same_sidecar), or that there were none."""
    new = f"new keys found and accepted: {', '.join(added)}" if added else "no new keys"
    return f"pictures: {n} byte-identical, {m} sidecars identical on their old keys; {new}"


def _largest_move(old: Path, new: Path) -> float:
    """World ft: the largest distance between where the old and the new placement (the transform.json in each
    folder) put the old control points."""
    d = json.loads((old / "transform.json").read_text())
    To = SheetTransform.from_json(d, old)
    Tn = SheetTransform.from_json(json.loads((new / "transform.json").read_text()), new)
    px = np.array([[g["px"], g["py"]] for g in d["gcps"]])
    return float(np.hypot(*(Tn.to_world(px) - To.to_world(px)).T).max())


def _same_folder(series: str, snap: Path, name: str) -> tuple[int, list[str]]:
    """(sheets in the snapshot's folder, differences) for one result folder; a snapshot with no sheets there is a
    difference, since nothing would have been compared."""
    old_dir, new_dir = Path(snap) / name / series, sheetdata.OUT / name / series
    if not old_dir.is_dir():
        return 0, [f"{name}: the snapshot has no {old_dir}"]
    old = {p.parent.name for p in old_dir.glob("*/transform.json")}
    if not old:
        return 0, [f"{name}: the snapshot's {old_dir} holds no transforms"]
    new = {p.parent.name for p in new_dir.glob("*/transform.json")}
    diffs = [f"{name}: {series}/{s} only in the snapshot" for s in sorted(old - new)]
    diffs += [f"{name}: {series}/{s} only in the rerun" for s in sorted(new - old)]
    for s in sorted(old & new):
        if (old_dir / s / "transform.json").read_bytes() != (new_dir / s / "transform.json").read_bytes():
            move = _largest_move(old_dir / s, new_dir / s)
            diffs.append(f"{name}: {series}/{s} differs, largest control point move {move:.3f} ft")
    return len(old), diffs


def same_transforms(series: str, snap: Path) -> list[str]:
    """Differences between the snapshot's and the live placed_tiled/ and placed_agree/ transforms; [] when every
    file is byte-identical and the sheet sets are the same."""
    return [d for name in FOLDERS for d in _same_folder(series, snap, name)[1]]


def same_record(old: dict, new: dict, added: set[str]) -> list[str]:
    """Differences between two records: every key of the old record must hold an equal value in the new one, and the
    new one has no other key; ties are compared pairwise on each old tie's own keys, and a new tie may carry only the
    keys in added beyond them."""
    diffs = []
    for key, v in old.items():
        if key not in new:
            diffs.append(f"record: {key} missing")
        elif key == "ties":
            nt = new["ties"]
            if len(nt) != len(v):
                diffs.append(f"record: {len(v)} ties before, {len(nt)} now")
            for n, (a, b) in enumerate(zip(v, nt)):
                diffs += [f"record: tie {n} {k} missing" for k in a if k not in b]
                diffs += [f"record: tie {n} {k} {a[k]!r} -> {b[k]!r}" for k in a if k in b and b[k] != a[k]]
                diffs += [f"record: tie {n} has the unexpected field {k}" for k in b if k not in a and k not in added]
        elif new[key] != v:
            if isinstance(v, dict) and isinstance(new[key], dict):
                diffs += [f"record: {key}/{k} differs" for k in sorted(set(v) | set(new[key]))
                          if v.get(k) != new[key].get(k)]
            else:
                diffs.append(f"record: {key} {v!r} -> {new[key]!r}")
    diffs += [f"record: {key} is new" for key in new if key not in old]
    return diffs


def record_check(series: str, snap: Path) -> list[str]:
    """same_record on the snapshot's and the live agree/<series>_agree.json, with the tie fields this plan adds; a
    missing record file is a difference that names it."""
    rec = Path("agree") / f"{series}_agree.json"
    old, new = Path(snap) / rec, sheetdata.OUT / rec
    for f in (old, new):
        if not f.is_file():
            return [f"record: no {f}"]
    return same_record(json.loads(old.read_text()), json.loads(new.read_text()), ADDED_TIE_FIELDS)


def _pictures(series: str, snap: Path) -> tuple[int, int, list[str], list[str], list[str]]:
    """(pictures compared, sidecars compared, differences, notes, the new sidecar keys accepted); a snapshot with no
    pictures or no sidecars for the series is a difference, since nothing would have been compared."""
    snap = Path(snap)
    pics = sorted(snap.glob(f"stitched/{series}_stitched*.jpg")) + sorted(snap.glob(f"agree/{series}_seam_*.jpg"))
    cars = sorted(snap.glob(f"stitched/{series}_stitched*.json"))
    diffs = [f"pictures: the snapshot {snap} holds no {series} {what}"
             for what, got in (("pictures", pics), ("sidecars", cars)) if not got]
    notes, added = [], set()
    for p in pics:
        live = sheetdata.OUT / p.relative_to(snap)
        if not live.exists():
            diffs.append(f"pictures: {live.relative_to(sheetdata.OUT)} missing")
        elif live.read_bytes() != p.read_bytes():
            diffs.append(f"pictures: {live.relative_to(sheetdata.OUT)} differs")
    for p in cars:
        live = sheetdata.OUT / p.relative_to(snap)
        if not live.exists():
            diffs.append(f"pictures: {live.relative_to(sheetdata.OUT)} missing")
            continue
        d, n, a = same_sidecar(json.loads(p.read_text()), json.loads(live.read_text()),
                               live.relative_to(sheetdata.OUT))
        diffs += d
        notes += n
        added |= set(a)
    return len(pics), len(cars), diffs, notes, sorted(added)


def same_pictures(series: str, snap: Path) -> list[str]:
    """Differences between the snapshot's stitched and seam pictures (byte for byte) and stitched sidecars (on the
    snapshot's keys, as same_sidecar compares them) and the live ones; [] when they all match."""
    return _pictures(series, snap)[2]


def main(argv: list | None = None) -> None:
    """The command line (argv, or sys.argv's): prints each check and exits 1 when there is any difference."""
    ap = argparse.ArgumentParser(description="Prove a rerun of a series moved nothing, against a snapshot.")
    ap.add_argument("series")
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--pictures", action="store_true", help="also compare the stitched and seam pictures")
    args = ap.parse_args(argv)
    whole_set(args.series, sheetdata.OUT)
    bad = False
    for name in FOLDERS:
        n, diffs = _same_folder(args.series, args.snapshot, name)
        print("\n".join(diffs) if diffs else f"{name}: {n} sheets byte-identical", flush=True)
        bad |= bool(diffs)
    diffs = record_check(args.series, args.snapshot)
    print("\n".join(diffs) if diffs else
          f"record: identical apart from the added tie fields {', '.join(sorted(ADDED_TIE_FIELDS))}", flush=True)
    bad |= bool(diffs)
    if args.pictures:
        n, m, diffs, notes, added = _pictures(args.series, args.snapshot)
        print("\n".join(diffs) if diffs else pictures_line(n, m, added), flush=True)
        if notes:
            print("\n".join(notes), flush=True)
        bad |= bool(diffs)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
