"""SPIKE (2026-11-27): place a whole series so its sheets tile the city and agree where they overlap.

Runs the two parts over a series and checks them.  Part 1 (agree.py): every sheet's fitted step 3 candidates go to
pick_sheets, which picks one per sheet from evidence, new ground and scale; the sheet is placed by a TPS through the
pick's matches (or by the lines step's refinement of it when step 3's own candidate was the one lines.py ran from).
Part 2 (seams.py): crossings that two overlapping sheets both drew become tie points, and each sheet is refit with
them.  Written (unless --no-write) under data/place/street-fingerprint/: placed_tiled/ (Part 1), placed_agree/
(Parts 1 and 2) and agree/<series>_agree.json, the record the checks and pictures read; each tie in the record names
the crossing of today's that step 3 matched on each side (today_a, today_b), or null.  A run is written whole beside
the old one and then swapped in by renames, so an interruption while writing leaves the old run whole and a sheet
that dropped out of this run keeps no old placement.  The one window left is the swap itself: for the instant of its
few renames a reader can find the new placed_tiled/ beside the old placed_agree/ and record, or one folder absent
between its two renames; every reader refuses such a set (series_set.whole_set).  The old run is kept beside until the
swap is done, and a run that finds a swap cut short puts the old run back first.  Today's placement is used for
checks only.

usage: agree_series.py SERIES [--no-write]
"""
import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import agree  # noqa: E402
import seams  # noqa: E402
import fingerprint as fp  # noqa: E402
import geom  # noqa: E402
import place_sheet  # noqa: E402
import run_series  # noqa: E402
import spectrum  # noqa: E402
import vote as oldvote  # noqa: E402
from series_set import FOLDERS  # noqa: E402  (this script's own result folders, the only ones it writes)
from sfzmaps import config, runner  # noqa: E402
from sfzmaps.place import inputs  # noqa: E402
from sfzmaps.transform import GCP, SheetTransform  # noqa: E402

CANDIDATES = 3   # existing need: Lake Merced is right only with 3 step 1 candidates
run_series.CANDIDATES = CANDIDATES


def candidates_of(sid: str, rec: dict) -> tuple[list, list]:
    """The fitted spikes with at least 4 pairs, in step 3's order, and a Cand for each."""
    series, sheet = sid.split("/")
    kept = agree.kept_outline(inputs.frame_cut(series, sheet))
    short = agree.short_side_px(kept)
    # existing: step 3's own minimum of 4 matched pairs for a placement (run_series.place)
    spikes = [r for r in rec.get("_spikes", []) if len(r["pairs"]) >= 4]
    cands = [agree.Cand(agree.evidence(r["score"]), agree.footprint(kept, r["pl"]), math.log(short * r["pl"][0]))
             for r in spikes]
    return cands, spikes


def base_transform(sid: str, spike: dict, rank: int, city: dict) -> tuple[SheetTransform, bool]:
    """(Part 1 placement, lines_reused): the lines step's placement when it was made from this very candidate."""
    folder = sheetdata.OUT / "placed_lines" / sid
    res = sheetdata.OUT / "placed" / sid / "result.json"
    if rank == 0 and (folder / "transform.json").exists() and res.exists():
        if math.isclose(json.loads(res.read_text())["score"], spike["score"], rel_tol=1e-12):
            return SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder), True
    page = sheetdata.scan(sid)["xy"] * [1, -1]
    gcps = [GCP(float(page[i, 0]), float(page[i, 1]), float(city["xy"][a, 0]), float(city["xy"][a, 1]), "auto")
            for i, a in spike["pairs"]]
    return SheetTransform(gcps, config.TPS_SMOOTHING), False


def _today_centre(sid: str):
    """Today's placement of the page centre (check only), or None without one."""
    wd = sheetdata.PIPE / "data" / "warp" / sid
    if not (wd / "transform.json").exists():
        return None
    sc = sheetdata.scan(sid)
    Tt = SheetTransform.from_json(json.loads((wd / "transform.json").read_text()), wd)
    return Tt.to_world(np.array([[sc["w"] / 2, sc["h"] / 2]]))[0]


def centre_vs_today(sid: str, T: SheetTransform) -> float | None:
    """Check only: ft between T's page centre and today's placement's."""
    c = _today_centre(sid)
    if c is None:
        return None
    sc = sheetdata.scan(sid)
    return float(np.hypot(*(T.to_world(np.array([[sc["w"] / 2, sc["h"] / 2]]))[0] - c)))


def _similarity_centre(sid: str, pl: tuple) -> float | None:
    c = _today_centre(sid)
    if c is None:
        return None
    sc = sheetdata.scan(sid)
    return float(np.hypot(*(geom.apply(*pl, np.array([[sc["w"] / 2, -sc["h"] / 2]]))[0] - c)))


def _control_residual(T: SheetTransform, gcps) -> list:
    px = np.array([[g.px, g.py] for g in gcps])
    w = np.array([[g.wx, g.wy] for g in gcps])
    d = np.hypot(*(T.to_world(px) - w).T)
    return [float(np.median(d)), float(d.max())]


def _stats(x: np.ndarray) -> list:
    return [float(np.median(x)), float(np.percentile(x, 90)), float(x.max())]


def _fmt(v):
    return "-" if v is None else f"{v:.0f}"


def write_series(series: str, transforms: dict, record: dict, out=None) -> list:
    """Write one run of the series whole: transforms = {folder name: {sid: transform json}} and the record.

    Every name, series and sheet is checked before anything is touched: exactly this script's own FOLDERS (a part of
    them would pair the new record with an old folder), a series name that cannot be one of the hidden working names,
    and sheets of that series.  Then each folder is written beside the old set (<name>/.<series>.new) and the record
    beside its file (agree/<series>_agree.json.tmp).  Only then are the folders swapped by renames (live to
    .<series>.old, .new to live) and the record moved into place last.  A folder with no live copy yet gets an empty
    marker file .<series>.none instead of an .old, before its rename, so a later run knows that live folder had
    nothing before it.  The .old folders and markers are removed after the record is in place, so until then the old
    set is still whole on disk.  A failure while writing leaves the old set live; the window left is the instant of
    the swap's renames, when a reader can see one folder swapped and not the other (the readers refuse that state:
    series_set.whole_set).  A run that finds a swap cut short (the record's .tmp still there, or an .old folder with
    no live one) first puts every .old folder back and removes every live folder marked .none, which no record ever
    named, so the old set is whole again.  Returns the live folders."""
    out = Path(out) if out is not None else sheetdata.OUT
    if not series or "/" in series or series.startswith("."):
        raise ValueError(f"not a series name: {series!r}")
    for name in transforms:
        if name not in FOLDERS:
            raise ValueError(f"not a folder this script writes: {name!r} (only {', '.join(FOLDERS)})")
    if set(transforms) != set(FOLDERS):
        raise ValueError(f"write_series writes {' and '.join(FOLDERS)} together, with the record; given "
                         f"{', '.join(transforms) or 'none'}")
    for by_sid in transforms.values():
        for sid in by_sid:
            parts = sid.split("/")
            if len(parts) != 2 or parts[0] != series or parts[1] in ("", ".", ".."):
                raise ValueError(f"not a sheet of series {series!r}: {sid!r}")
    rec_dir = out / "agree"
    rec, tmp = rec_dir / f"{series}_agree.json", rec_dir / f"{series}_agree.json.tmp"

    def paths(name):
        return out / name / series, out / name / f".{series}.new", out / name / f".{series}.old"

    def none_marker(name):
        return out / name / f".{series}.none"

    cut_short = tmp.exists()
    for name in FOLDERS:                       # this script's own leftovers, from an interrupted earlier run
        folder, new, old = paths(name)
        if old.is_dir():
            if cut_short or not folder.exists():
                if folder.exists():
                    shutil.rmtree(folder)
                old.rename(folder)
            else:                              # a finished swap whose .old was not removed yet
                shutil.rmtree(old)
        if none_marker(name).exists():
            if cut_short and folder.exists():  # swapped in with nothing before it, and never recorded
                shutil.rmtree(folder)
            none_marker(name).unlink()
        if new.is_dir():
            shutil.rmtree(new)
    tmp.unlink(missing_ok=True)
    for name, by_sid in transforms.items():
        new = paths(name)[1]
        new.mkdir(parents=True)
        for sid, tj in by_sid.items():
            folder = new / sid.split("/")[1]
            folder.mkdir()
            (folder / "transform.json").write_text(json.dumps(tj))
    rec_dir.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(record, indent=1, default=float))
    for name in transforms:
        folder, new, old = paths(name)
        if folder.exists():
            folder.rename(old)
        else:
            none_marker(name).touch()
        new.rename(folder)
    os.replace(tmp, rec)
    for name in transforms:
        old = paths(name)[2]
        if old.exists():
            shutil.rmtree(old)
        none_marker(name).unlink(missing_ok=True)
    return [paths(name)[0] for name in transforms]


def moved_note(k: int, tab: list) -> str:
    """When the pick is not step 3's (candidate 1), what step 3's candidate had, so a move because its ground was
    drawn by others shows.  Reporting only; "" when the pick is step 3's."""
    if k == 0:
        return ""
    return (f" | step 3's candidate 1 had evidence {tab[0][1]:.0f}, new ground {100 * tab[0][2]:.0f}%, "
            f"scale fit {tab[0][3]:.2f}")


def main(series: str, write: bool) -> None:
    spectrum.MAX_SIDE = run_series.SIDE
    city = sheetdata.city()
    tree = cKDTree(city["xy"])
    nums = place_sheet.training_numbers()
    cvec = oldvote.cells_vec_from_table(nums["table"], len(nums["table"]["bands"]) - 1)
    core = min(c["core"] for c in nums["table"]["bands"][-1]["cells"] if "core" in c)
    tol = 3 * math.sqrt(2) * core
    zone = fp.zone_ft(city["xy"])
    todo, _ = run_series.sheets_of(series)

    cands, spikes = {}, {}
    for sid in todo:
        rec = run_series.place(sid, city, tree, nums, cvec, tol, zone)
        cs, sp = candidates_of(sid, rec)
        if not cs:
            print(f"{sid}: no candidate, left out", flush=True)
            continue
        cands[sid], spikes[sid] = cs, sp
    pick, passes, info = agree.pick_sheets(cands)

    # Part 1 placements, then the seam sheets
    base, reused, sheets = {}, {}, {}
    for sid in cands:
        k = pick[sid]
        base[sid], reused[sid] = base_transform(sid, spikes[sid][k], k, city)
        sc = sheetdata.scan(sid)
        sheets[sid] = seams.Sheet(sc["xy"] * [1, -1], base[sid], cands[sid][k].foot, dict(spikes[sid][k]["pairs"]),
                                  base[sid].median_scale_ft_per_px((sc["h"], sc["w"])))
    tl = seams.ties(sheets, city["xy"], cvec)
    refit = seams.with_ties(sheets, tl)
    before, after = seams.apart(base, sheets, tl), seams.apart(refit, sheets, tl)

    # the record
    sheet_rec = {}
    for sid in cands:
        k = pick[sid]
        centres = [_similarity_centre(sid, r["pl"]) for r in spikes[sid]]
        table = [[info["log_values"][sid][m], cands[sid][m].evidence, info["shares"][sid][m], info["w"][sid][m],
                  centres[m]] for m in range(len(cands[sid]))]
        sheet_rec[sid] = {"pick": k, "candidates": len(cands[sid]), "value_table": table,
                          "centre_tiled_ft": centre_vs_today(sid, base[sid]),
                          "centre_agree_ft": centre_vs_today(sid, refit[sid]),
                          "ties_added": len(refit[sid].gcps) - len(base[sid].gcps), "lines_reused": reused[sid],
                          "control_residual_ft": {"before": _control_residual(base[sid], base[sid].gcps),
                                                  "after": _control_residual(refit[sid], base[sid].gcps)}}
    tie_rec = []
    core0 = float(cvec(np.zeros(1))[0][0])
    after_sheets = {sid: seams.Sheet(s.page, refit[sid], s.foot, s.today, s.ft_per_px) for sid, s in sheets.items()}

    def weight(group, sid, n):
        """1 / spread^2 of the sheet's estimate of crossing n: core at zero when step 3 matched it to today's."""
        s = group[sid]
        return 1.0 / (core0 if n in s.today else seams.spread_at(s, n, cvec)) ** 2

    for t, b, a in zip(tl, before, after):
        ta, tb = sheets[t.a].today.get(t.i), sheets[t.b].today.get(t.j)
        tie_rec.append({"a": t.a, "i": t.i, "b": t.b, "j": t.j, "kind": t.kind, "target": [float(v) for v in t.target],
                        "wa_before": weight(sheets, t.a, t.i), "wb_before": weight(sheets, t.b, t.j),
                        "wa_after": weight(after_sheets, t.a, t.i), "wb_after": weight(after_sheets, t.b, t.j),
                        "before_ft": float(b), "after_ft": float(a),
                        "today_a": None if ta is None else int(ta), "today_b": None if tb is None else int(tb)})
    by_kind = {}
    for kd in sorted({t.kind for t in tl}):
        m = np.array([t.kind == kd for t in tl])
        by_kind[kd] = {"n": int(m.sum()), "before": _stats(before[m]), "after": _stats(after[m])}
    by_pair = {}
    for key in sorted({f"{t.a}|{t.b}" for t in tl}):
        m = np.array([f"{t.a}|{t.b}" == key for t in tl])
        by_pair[key] = {"n": int(m.sum()), "neither": int(sum(1 for t, x in zip(tl, m) if x and t.kind == "neither")),
                        "before_median": float(np.median(before[m])), "after_median": float(np.median(after[m]))}
    record = {"passes": passes, "pi": info["pi"], "sheets": sheet_rec, "ties": tie_rec, "by_kind": by_kind,
              "by_pair": by_pair}

    # the printout
    for sid in cands:
        r, k = sheet_rec[sid], pick[sid]
        lv, tab = info["log_values"][sid], r["value_table"]
        others = [m for m in range(len(lv)) if m != k]
        m2 = max(others, key=lambda m: lv[m]) if others else None
        nxt = (f"next best {math.exp(lv[m2]):.1f} (candidate {m2 + 1}, {_fmt(tab[m2][4])} ft from today's)"
               if m2 is not None else "no other candidate")
        print(f"{sid} picks candidate {k + 1} of {r['candidates']} (step 3: 1) | value {math.exp(lv[k]):.1f} "
              f"(evidence {tab[k][1]:.0f}, new ground {100 * tab[k][2]:.0f}%, scale fit {tab[k][3]:.2f}) | {nxt} | "
              f"centre {_fmt(r['centre_tiled_ft'])} ft from today's | lines reused: "
              f"{'yes' if r['lines_reused'] else 'no'}{moved_note(k, tab)}", flush=True)
    print(f"passes {passes}, pi {info['pi']:.2f}", flush=True)
    for kd, s in by_kind.items():
        b, a = s["before"], s["after"]
        print(f"{kd}: {s['n']} shared crossings, apart before median {b[0]:.1f} / p90 {b[1]:.1f} / max {b[2]:.1f} ft, "
              f"after {a[0]:.1f} / {a[1]:.1f} / {a[2]:.1f} ft", flush=True)
    for key, s in sorted(by_pair.items(), key=lambda kv: -kv[1]["neither"]):
        print(f"{key}: {s['n']} shared crossings, {s['neither']} neither, median apart "
              f"{s['before_median']:.1f} -> {s['after_median']:.1f} ft", flush=True)
    for sid in cands:
        r = sheet_rec[sid]
        (bm, bx), (am, ax) = r["control_residual_ft"]["before"], r["control_residual_ft"]["after"]
        print(f"{sid}: +{r['ties_added']} tie points | control points from their targets: median {bm:.2f} -> {am:.2f}, "
              f"max {bx:.1f} -> {ax:.1f} ft | centre {_fmt(r['centre_tiled_ft'])} -> {_fmt(r['centre_agree_ft'])} ft "
              f"from today's", flush=True)

    if write:
        transforms = {name: {sid: runner._transform_json(by_sid[sid], "auto") for sid in cands}
                      for name, by_sid in (("placed_tiled", base), ("placed_agree", refit))}
        for folder in write_series(series, transforms, record):
            print(f"wrote {folder} ({len(cands)} sheets)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Place a whole series so its sheets tile the city and agree.")
    ap.add_argument("series")
    ap.add_argument("--no-write", action="store_true", help="print only; write nothing")
    args = ap.parse_args()
    main(args.series, not args.no_write)
