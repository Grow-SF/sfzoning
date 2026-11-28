"""SPIKE (2026-11-27): agree_series.py's result folders, and the check that what is on disk is one whole set.

agree_series.write_series writes a series' run beside the old one and swaps it in by renames, the record last.  A
process that dies during the swap leaves a mixed set on disk (a new placed_tiled/ beside the old placed_agree/ and
record, or a folder missing) until the next agree_series.py run puts it right.  Every script of this spike that
reads placed_tiled/, placed_agree/ or the record calls whole_set first (stitch.py when its kinds hold either
folder, seam_look.py, diff_today.py, spot_look.py, rerun_check.py, tiling.py; warpbox.py reads only for spot_look
and diff_today), so it refuses such a set instead of reading it without a word.
No heavy imports: agree_series.py, rerun_check.py and the readers all import this.
"""
from pathlib import Path

FOLDERS = ("placed_tiled", "placed_agree")   # agree_series.py's own result folders, the only ones it writes


def interrupted_write(series: str, out: Path) -> list[Path]:
    """The leftovers under out that show a swap of the series begun and not finished; [] when the live folders and
    the record are one whole recorded set.  The states write_series passes through:
    - the record's .tmp written, no folder swapped yet (only .new folders beside): the old set is whole: [];
    - a folder renamed to <name>/.<series>.old, or marked <name>/.<series>.none (it had no live copy), while the
      record's .tmp is still there: the swap, or a later run's putting back of the old set, was cut short: listed;
    - an .old folder with no live folder beside it: a folder is missing: listed;
    - .old folders or .none markers left after the record moved into place (its .tmp gone): the new set is whole
      and recorded, and only their removal is left: [].
    """
    out = Path(out)
    tmp = out / "agree" / f"{series}_agree.json.tmp"
    found = []
    for name in FOLDERS:
        old, none = out / name / f".{series}.old", out / name / f".{series}.none"
        if tmp.exists():
            found += [p for p in (old, none) if p.exists()]
        elif old.exists() and not (out / name / series).exists():
            found.append(old)
    return found + [tmp] if found and tmp.exists() else found


def whole_set(series: str, out: Path) -> None:
    """Refuse (SystemExit with a plain message) while interrupted_write finds a cut-short swap of the series under
    out; return None when what is on disk is one whole recorded set.  Refused: an .old or .none while the record's
    .tmp is there (a swap or a putting back cut short), and an .old with no live folder (a folder missing).  Passed,
    because the live folders and the record are then one whole recorded set: a lone .tmp with only .new folders
    beside (no folder swapped yet: the old set), and .old or .none left after the record moved into place (the new
    set; only their removal is left).  A reader refused there would be stopped for nothing."""
    found = interrupted_write(series, out)
    if found:
        raise SystemExit(f"an interrupted write of {series} was found: run agree_series.py {series} again "
                         f"(left over: {', '.join(str(p) for p in found)})")
