"""Every placement of a sheet scored the same way, side by side (issue #69 plan, Task 4; THE SCORE, owner 11-22): the
report of data/place/<series>/report.md and report.json, with its pictures in data/place/<series>/report/.

Per sheet, per placement present:
  today                  after the warp (data/warp: control points from corner matching, then the warp's correction)
  today before the warp  the same control points without the warp's correction (data/work)
  start                  no warp: a similarity from the sheet's raw reads and printed lines (`sfzmaps place start`)
  start + fine           the start, then the sheet warp's own line fit run from it with no control points
                         (`sfzmaps place fine`); and the same fit with the thin-ink cut fixed (`--thin-half-width`,
                         an ablation), one row each
each gets the block-boundary offsets in ft (`measures.street_cuts`, `summarise_cuts`), the same against today's on
the block sides today's measured (`compare_cuts`), the block-number reads inside their own block (`reads_in_blocks`),
the distance from today's placement on printed ground and on blank paper, the bending of straight print (M2,
`bend_ft`), and, independent of the score, where it puts today's street crossings against the crossings marked by
hand (`placement_vs_marks`).  Pictures: today's block faces through today, the start and the fine fits
(`look.overlay`), and each placement's offsets (`look.street_offsets`).  Report-only: nothing here steers a fit."""
from __future__ import annotations

import json
import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from sfzmaps import config
from sfzmaps.place import finefit, look, measures
from sfzmaps.place import inputs as place_inputs

log = logging.getLogger(__name__)

TODAY, BEFORE, START, FINE = "today", "today before the warp", "start", "start + fine"   # engineering: names
FIXED_CUT = "start + fine, thin-ink cut fixed at {px:g} px"                              # engineering: a name
# measure-definition: issue #69 Task 4 (say whether a number is before or after the warp)
WHEN = {TODAY: "after the warp",
        BEFORE: "before the warp",
        START: "no warp (a similarity)",
        FINE: "the warp's line fit, run from the start",
        FIXED_CUT: "the warp's line fit, run from the start"}
# measure-definition: issue #69 Task 4 (what each placement is, in plain words)
WHAT = {TODAY: "today's published placement: control points from the old corner matching, then the sheet warp's "
               "correction (data/warp)",
        BEFORE: "today's control points without the warp's correction (data/work)",
        START: "scale, rotation and shift from the sheet's own reads and printed lines, nothing from the old "
               "pipeline (`sfzmaps place start`)",
        FINE: "the start, then the sheet warp's own line fit run from it, with no control points; its thin-ink cut "
              "(the widest stroke counted as a block line) measured on the sheet (`sfzmaps place fine`)",
        FIXED_CUT: "the same fit with the thin-ink cut fixed (`sfzmaps place fine --thin-half-width`): set to today's "
                   "warp's value, it differs from today only in having no control points"}
MARK_PX = 1.0                    # measure-definition: issue #69 Task 9 eye check (two markers agree to about 1 px)
GOOD = "good"                    # measure-definition: crossing_marks.csv (a marker's confidence starting "good")


def report_dir(series: str) -> Path:
    return config.DATA_DIR / "place" / series


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in name.replace(" + ", " plus ")).strip("-")


def placements(series: str, sheet: str) -> tuple[dict, list[str], dict]:
    """The placements of a sheet present (name -> `measures.Placed`, in report order), notes on them, and each fine
    fit's thin-ink cut (name -> px).  The start is the one the fine fit started from when there is a fine fit (its
    placement.json), else start.json's best."""
    out = {TODAY: measures.today(series, sheet), BEFORE: measures.before_warp(series, sheet)}
    notes, cuts = [], {}
    saved = None
    if (finefit.place_dir(series, sheet) / "start.json").exists():
        try:
            saved = finefit.load_start(series, sheet)
        except ValueError as e:
            notes.append(str(e))
    fits = {}
    for folder in finefit.fine_variants(series, sheet):
        doc = json.loads((folder / "placement.json").read_text())
        fit = doc.get("fit", {})
        name = FINE if folder.name == "fine" else FIXED_CUT.format(px=float(fit["block_line_half_width_px"]))
        fits[name] = finefit.load_fine(series, sheet, folder)
        cuts[name] = fit.get("block_line_half_width_px")
    bases = {k: f.base.as_dict() for k, f in fits.items()}
    if fits:
        first = next(iter(fits.values())).base
        out[START] = first
        if any(b != first.as_dict() for b in bases.values()):
            notes.append("the fine fits ran from different starts; the start row is the first's")
        if saved is not None and saved.as_dict() != first.as_dict():
            notes.append("start.json now holds another start than the one the fine fit ran from; this report scores "
                         f"the fine fit's ({first.as_dict()}); run `sfzmaps place fine {series} {sheet}` again")
    elif saved is not None:
        out[START] = saved
    out.update(fits)
    return out, notes, cuts


def todays_thin_cut(series: str, sheet: str) -> float | None:
    """today's warp's thin-ink cut on the sheet (`sheetwarp.sheet.Sheet.block_line_half_width`: the 75th percentile of
    the ink's half width along today's block outlines), or None where today's placed files are missing"""
    from sfzmaps.sheetwarp.sheet import Sheet
    try:
        return float(Sheet(series, sheet).block_line_half_width)
    except (OSError, ValueError, KeyError):
        return None


def _bend(lines, p) -> dict:
    b = measures.bend_ft(lines, p)
    if not len(b):
        return {"lines": 0, "median": None, "p90": None}
    mids = p.to_world(np.vstack([(ln.p0 + ln.p1) / 2 for ln in lines]))
    return {"lines": int(len(b)), "median": measures._num(np.median(b)),
            "median_interval": [measures._num(x) for x in measures.tile_interval(b, mids, measures.TILE_FT)],
            "p90": measures._num(measures._p90(b)),
            "p90_interval": [measures._num(x) for x in measures.tile_interval(b, mids, measures.TILE_FT,
                                                                                stat=measures._p90)]}


def _local_scale(p, px: np.ndarray) -> np.ndarray:
    """ft per page px of placement p at page px (sqrt |det| of its px -> ft map over one px)"""
    w0 = p.to_world(px)
    wx, wy = p.to_world(px + [1.0, 0.0]) - w0, p.to_world(px + [0.0, 1.0]) - w0
    return np.sqrt(np.abs(wx[:, 0] * wy[:, 1] - wx[:, 1] * wy[:, 0]))


def distance_split(p, today, today_cuts: pd.DataFrame) -> dict:
    """How far p puts today's block faces from where today puts them (ft, at today's local scale), split by what
    today's own cuts found there: on printed ground (the faces of the units measured under today) and on blank paper
    (the faces of the units "not printed" for want of any ink); median, p90 and the count of face points each."""
    out = {}
    for key, rows in (("printed", today_cuts["state"] == "measured"),
                      ("blank", (today_cuts["state"] == "not printed")
                       & (today_cuts["not_printed_kind"] == measures.NO_INK))):
        faces = [np.asarray(f, float).reshape(-1, 2) for f in today_cuts.loc[rows, "face_px"]]
        q = np.vstack(faces) if faces else np.zeros((0, 2))
        q = q[np.isfinite(q).all(1)]
        if not len(q):
            out[key] = {"points": 0, "median": None, "p90": None}
            continue
        w = today.to_world(q)
        d = np.hypot(*(p.to_page(w) - q).T) * _local_scale(today, q)
        d = d[np.isfinite(d)]
        out[key] = {"points": int(len(d)), "median": measures._num(np.median(d)) if len(d) else None,
                    "p90": measures._num(measures._p90(d)) if len(d) else None}
    return out


def _node_points() -> dict[str, np.ndarray]:
    """each street node (its cnn, as measures._node gives it) -> its world point: the mean of the ends of the
    centre lines that start or end there"""
    s = place_inputs._streets()
    ends: dict[str, list] = {}
    for f, t, g in zip(s["f_node_cnn"], s["t_node_cnn"], s.geometry):
        if g is None or g.is_empty:
            continue
        c = np.asarray(g.coords, float)[:, :2]
        for node, xy in ((measures._node(f), c[0]), (measures._node(t), c[-1])):
            if node:
                ends.setdefault(node, []).append(xy)
    return {k: np.mean(v, axis=0) for k, v in ends.items()}


def _stats(px: list[float], ft: list[float]) -> dict:
    if not px:
        return {"n": 0, "median_px": None, "max_px": None, "median_ft": None, "max_ft": None}
    return {"n": len(px), "median_px": measures._num(np.median(px)), "max_px": measures._num(np.max(px)),
            "median_ft": measures._num(np.median(ft)), "max_ft": measures._num(np.max(ft))}


def placement_vs_marks(series: str, sheet: str, p) -> dict:
    """Independent of THE SCORE: per crossing of the sheet marked by hand (inputs/<series>/crossing_marks.csv, the
    printed crossing's page px by each marker), where p puts today's crossing node (its world point through
    `to_page`) against the mean of the marks, in px and in ft (p's local scale there).  The median and max over the
    crossings; the same over the crossings every marker called good; and the markers' own disagreement (each pair's
    distance, px and ft): the marks are good to about MARK_PX px."""
    path = measures.marks_path(series)
    marks = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(
        columns=["sheet", "crossing", "marker", "px", "py"])
    marks = marks[marks["sheet"] == sheet]
    nodes = _node_points()
    per = []
    for crossing, g in marks.groupby("crossing", sort=True):
        node = nodes.get(measures._node(crossing))
        pts = g[["px", "py"]].astype(float).to_numpy()
        conf = g["confidence"].fillna("").str.strip().str.lower() if "confidence" in g else pd.Series([""] * len(g))
        rec = {"crossing": str(crossing), "marks": int(len(g)), "good": bool(conf.str.startswith(GOOD).all())}
        mean = pts.mean(0)
        scale = float(_local_scale(p, mean[None])[0])
        rec["marker_vs_marker_px"] = [float(np.hypot(*(pts[i] - pts[j]))) for i in range(len(pts))
                                      for j in range(i + 1, len(pts))]
        rec["scale_ft_per_px"] = scale
        if node is None:
            rec["why"] = "no street node of that number"
        else:
            at = p.to_page(node[None])[0]
            rec["placed_px"] = [float(v) for v in at]
            rec["off_px"] = float(np.hypot(*(at - mean)))
            rec["off_ft"] = rec["off_px"] * scale
        per.append(rec)
    placed = [r for r in per if "off_px" in r]
    good = [r for r in placed if r["good"]]
    mm = [(d, d * r["scale_ft_per_px"]) for r in per for d in r["marker_vs_marker_px"]]
    return {"crossings": len(per), "all": _stats([r["off_px"] for r in placed], [r["off_ft"] for r in placed]),
            "both_good": _stats([r["off_px"] for r in good], [r["off_ft"] for r in good]),
            "marker_vs_marker": _stats([v[0] for v in mm], [v[1] for v in mm]), "per_crossing": per}


def sheet_report(series: str, sheet: str) -> dict:
    """The scores of every placement of the sheet present, with its pictures written to report/."""
    pics = report_dir(series) / "report"
    pics.mkdir(parents=True, exist_ok=True)
    ps, notes, fine_cuts = placements(series, sheet)
    today = ps[TODAY]
    shape = measures.frame_cut(series, sheet).shape
    lines = measures.straight_lines(series, sheet)
    cuts = {name: measures.street_cuts(series, sheet, p) for name, p in ps.items()}
    rows = {}
    for name, p in ps.items():
        kind = FIXED_CUT if name.startswith(FINE + ",") else name
        row = {"when": WHEN[kind], "what": WHAT[kind], "ft_per_px": measures._num(p.ft_per_px(shape)),
               "boundaries": measures.summarise_cuts(cuts[name], measures.TILE_FT),
               "reads_in_blocks": measures.reads_in_blocks(series, sheet, p),
               "bend_ft": _bend(lines, p), "marks": placement_vs_marks(series, sheet, p)}
        if name in fine_cuts:
            row["thin_half_width_px"] = fine_cuts[name]
        if name != TODAY:
            row["against_today"] = measures.compare_cuts(cuts[TODAY], cuts[name], measures.TILE_FT)
            row["distance_to_today_ft"] = measures.distance_ft(p, today, series, sheet)
            row["distance_to_today_split_ft"] = distance_split(p, today, cuts[TODAY])
        offsets = pics / f"{sheet}_offsets_{_slug(name)}.png"
        look.street_offsets(series, sheet, cuts[name], offsets, label=f"{name} ({row['when']})")
        row["offsets_picture"] = str(offsets.relative_to(report_dir(series)))
        rows[name] = row
    shown = {k: p for k, p in ps.items() if k != BEFORE}
    overlay = look.overlay(series, sheet, shown, pics / f"{sheet}_overlay.png")
    return {"sheet": sheet, "placements": rows, "notes": notes, "todays_thin_cut_px": todays_thin_cut(series, sheet),
            "overlay_picture": str(overlay.relative_to(report_dir(series))), "overlay_shows": list(shown)}


def _f(x, nd: int = 1) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def _interval(iv, nd: int = 1) -> str:
    return "" if not iv or iv[0] is None else f" [{_f(iv[0], nd)} to {_f(iv[1], nd)}]"


HEADERS = ["placement", "before or after the warp",                       # measure-definition: issue #69 Task 4
           "block boundaries off by (ft): typical / 90% within / worst",
           "block sides measured (share of those on kept paper)",
           "against today on the same block sides: typical change (ft), sides lost",
           "labels inside their own block",
           "distance from today's placement on printed ground (ft): typical (90% within)",
           "distance from today's placement on blank paper (ft): typical (90% within)",
           "straight print bent by (ft): typical / 90%"]
MARK_HEADERS = ["placement",                                               # measure-definition: issue #69 Task 4
                "street crossings against the hand marks: typical / worst (px; ft)",
                "only crossings both markers were sure of: typical / worst (px; ft)"]


def _dist(d: dict | None) -> str:
    return "–" if d is None or d.get("median") is None else f"{_f(d['median'])} ({_f(d['p90'])})"


def _row(name: str, r: dict) -> list[str]:
    b = r["boundaries"]
    off = b["offset_ft"]
    measured = (f"{b['states']['measured']} of {b['units']} ({_f(100 * b['measured_share'], 0)}%)"
                if b.get("measured_share") is not None else f"{b['states']['measured']} of {b['units']}")
    boundaries = (f"{_f(off['median'])}{_interval(off.get('median_interval'))} / {_f(off['p90'])}"
                  f"{_interval(off.get('p90_interval'))} / {_f(off['max'])}")
    a = r.get("against_today")
    if a is None:
        against = "(the reference)"
    else:
        d = a["paired_diff_ft"]
        sign = "+" if d["median"] is not None and d["median"] > 0 else ""
        share = _f(100 * a["dropout_share"], 1) if a.get("dropout_share") is not None else "–"
        against = (f"{sign}{_f(d['median'])}{_interval(d.get('median_interval'))}, {a['dropouts']} of "
                   f"{a['units']} ({share}%)")
    rb = r["reads_in_blocks"]
    labels = (f"{rb['inside']} of {rb['reads']} ({_f(100 * rb['share'], 0)}%)" if rb.get("share") is not None
              else "no reads")
    split = r.get("distance_to_today_split_ft") or {}
    bend = r["bend_ft"]
    bent = f"{_f(bend['median'], 2)} / {_f(bend['p90'], 2)} ({bend['lines']} lines)"
    return [name, r["when"], boundaries, measured, against, labels, _dist(split.get("printed")),
            _dist(split.get("blank")), bent]


def _mark_cell(s: dict | None) -> str:
    if not s or not s.get("n"):
        return "no marked crossings"
    return (f"{_f(s['median_px'])} / {_f(s['max_px'])} px; {_f(s['median_ft'])} / {_f(s['max_ft'])} ft "
            f"({s['n']} crossings)")


def _mark_row(name: str, r: dict) -> list[str]:
    m = r.get("marks") or {}
    return [name, _mark_cell(m.get("all")), _mark_cell(m.get("both_good"))]


HOW_TO_READ = (                                                            # measure-definition: issue #69 Task 4 review
    "How to read this. The fine fit pulls today's block lines onto the printed lines, and THE SCORE reads much the "
    "same thing (how far the printed block edges are from today's), so a fit row scoring well mostly says it sits "
    "close to the print. Two signs do not come from that: where each placement puts today's street crossings "
    "against the crossings two people marked by hand on the scan (their marks agree to about 1 px, 4 ft, so "
    "differences smaller than that say nothing), and how much each placement bends lines that are straight on the "
    "print. Distances from today's placement are split: on printed ground the print decides both, on blank paper "
    "neither has anything to go by. Rows that differ from today in more than one way: \"start + fine\" has no "
    "control points AND its own thin-ink cut (the widest stroke counted as a block line); the row with the cut "
    "fixed at today's warp's value differs from today only in having no control points; \"start\" has no warp at "
    "all.")


def markdown(series: str, sheets: list[dict]) -> str:
    out = [f"# Placement report: {series}", "",
           "Every placement of each sheet scored the same way (THE SCORE: how far the printed block boundaries are "
           "from today's lot lines, by cuts across today's streets). Brackets are 95% intervals from a bootstrap "
           "over squares one block across. \"Against today\" compares each placement with today's on the block "
           "sides today's measured: a positive change means farther off than today; a side lost is one today "
           "measures and this placement does not.", "", HOW_TO_READ, "",
           "Which placement is before or after the warp:", ""]
    out += [f"- **{k.format(px=0).replace(' 0 px', ' N px')}** ({WHEN[k]}): {WHAT[k]}" for k in WHAT]
    for s in sheets:
        out += ["", f"## {s['sheet']}", "", "| " + " | ".join(HEADERS) + " |", "|" + "---|" * len(HEADERS)]
        out += ["| " + " | ".join(_row(k, r)) + " |" for k, r in s["placements"].items()]
        any_marks = next(iter(s["placements"].values()), {}).get("marks", {})
        mm = any_marks.get("marker_vs_marker") or {}
        out += ["", "Against the crossings marked by hand (independent of THE SCORE; the two markers' own "
                    f"disagreement: typical {_f(mm.get('median_px'))} px, {_f(mm.get('median_ft'))} ft, worst "
                    f"{_f(mm.get('max_px'))} px):", "",
                "| " + " | ".join(MARK_HEADERS) + " |", "|" + "---|" * len(MARK_HEADERS)]
        out += ["| " + " | ".join(_mark_row(k, r)) + " |" for k, r in s["placements"].items()]
        cuts = {k: r["thin_half_width_px"] for k, r in s["placements"].items() if r.get("thin_half_width_px")}
        if cuts or s.get("todays_thin_cut_px") is not None:
            out += ["", "Thin-ink cut (the widest stroke half width counted as a block line, px): today's warp "
                        f"{_f(s.get('todays_thin_cut_px'), 2)}; " + "; ".join(f"{k} {_f(v, 2)}" for k, v in cuts.items())]
        out += ["", f"Overlay ({', '.join(s['overlay_shows'])}: today green, start blue, start + fine orange, the "
                    f"fixed-cut fit magenta): [{s['overlay_picture']}]({s['overlay_picture']})", ""]
        out += [f"Offsets, {k}: [{r['offsets_picture']}]({r['offsets_picture']})  " for k, r in s["placements"].items()]
        out += [f"Note: {n}" for n in s["notes"]]
    return "\n".join(out) + "\n"


def _log_to_stderr(level: int) -> None:
    logging.basicConfig(level=level, format="%(message)s")


def report(series: str, sheets: list[str], workers: int = 1) -> Path:
    """The report of `sheets` (`sheet_report` each, `workers` sheets at a time in worker processes) into
    data/place/<series>/report.md and report.json; returns report.md's path."""
    if workers <= 1 or len(sheets) <= 1:
        done = [sheet_report(series, s) for s in sheets]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_log_to_stderr,
                                 initargs=(logging.getLogger().getEffectiveLevel(),)) as pool:
            done = list(pool.map(sheet_report, [series] * len(sheets), sheets))
    folder = report_dir(series)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps({"series": series, "sheets": done}, indent=1, allow_nan=False))
    md = folder / "report.md"
    md.write_text(markdown(series, done))
    return md
