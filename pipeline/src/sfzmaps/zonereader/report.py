"""The solve's report: pure ground-truth measures on April 2000 (data errors left out and every lot),
wrong lots by quarter, largest incidents, holes by cause, held-out wall log loss, placement summary,
and `ZoneSpotter` trust calibration.

Writes `report.json` and `report.md` into the run's folder (`runs.assemble_dir`). Nothing in them is a
wall-clock timestamp: the same run gives identical bytes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from sfzmaps.zonereader import paths, runs
from sfzmaps.zonereader.city import base_wall_odds, city, load_run
from sfzmaps.zonereader.codes import table_vocabulary
from sfzmaps.zonereader.labels import readings, scoring_source
from sfzmaps.zonereader.measures import Table, data_error_lots, incidents, score

PROBABILITY_FLOOR = 1e-6    # the walls' log loss counts a probability below this as this (as the walls' own does)
MEASURES = {
    "lines_drawn": "Table district lines the map draws",
    "drawn_are_table_lines": "Lines the map draws that are table lines",
    "labels_right": "Zoning labels whose district comes out right",
    "holes": "Holes (short breaks in a drawn district line)",
    "incidents": "Wrong-lot incidents (one connected mistake = 1)",
    "wrong_lots": "Wrong lots",
}
CALIBRATION_BINS = (0.0, 0.5, 0.7, 0.9, 0.97, 0.99, 1.0)
CALIBRATION_STEPS = 50
DIGITS = 6


def _r(x) -> float:
    return round(float(x), DIGITS)


def _rounded(v):
    """`v` with every float in it (in dicts and lists too) rounded to `DIGITS` decimals."""
    if isinstance(v, dict):
        return {k: _rounded(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_rounded(x) for x in v]
    return _r(v) if isinstance(v, (float, np.floating)) else v


def six_measures(codes: np.ndarray, exclude: np.ndarray) -> dict:
    """The six measures of `codes` (one per lot) and their companions, leaving `exclude` out of borders/labels/holes."""
    s = score(codes, Table(exclude))
    i = incidents(codes)
    return {
        "lines_drawn": _r(s["recall"]),
        "lines_drawn_by_length": _r(s["recall_ft"]),
        "drawn_are_table_lines": _r(s["precision"]),
        "drawn_are_table_lines_by_length": _r(s["precision_ft"]),
        "labels_right": _r(s["zoning_labels"]),
        "zoning_labels": s["n_zoning_labels"],
        "all_labels_right": _r(s["labels"]),
        "all_labels": s["n_labels"],
        "holes": int(s["holes"]),
        "hole_ft": _r(s["hole_ft"]),
        "missed_runs_over_100_ft": int(s["long_runs"]),
        "missed_run_miles": _r(s["long_miles"]),
        "incidents": i["incidents"],
        "wrong_lots": i["wrong_lots"],
        "incidents_of_100_lots": int(i["big"]),
        "lots_in_them": int(i["lots_in_big"]),
    }


def top_reading_calibration() -> dict:
    """Calibration of `ZoneSpotter`'s stated top-reading probabilities against April 2000 parcel ground truth."""
    C = city()
    vocabulary = table_vocabulary(C.lots)
    trust, right = [], []
    for k, q in enumerate(paths.QUARTERS):
        rd = readings(q, vocabulary, scoring_source())
        p_code_arr = getattr(rd, "p_code", None)
        best, lot_of = {}, {}
        for r in np.flatnonzero(~rd.far):
            if p_code_arr is not None and not (float(p_code_arr[r]) > 0.5):
                continue
            label = int(rd.label[r])
            T = best.setdefault(label, np.zeros(len(rd.names)))
            T[rd.code[r]] = max(T[rd.code[r]], rd.trust[r])
            lot_of[label] = int(rd.lot[r])
        for label in sorted(best):
            lot = lot_of[label]
            if C.quarter[lot] != k or not C.known[lot]:
                continue
            top = int(np.argmax(best[label]))
            trust.append(best[label][top])
            right.append(rd.names[top] == C.table_raw[lot])
    t, y = np.array(trust, float), np.array(right, float)
    t_clipped = np.clip(t, 1e-3, 1 - 1e-3)
    x = np.c_[np.ones(len(t)), np.log(t_clipped / (1 - t_clipped))]
    identity = np.array([0.0, 1.0], float)
    w = np.zeros(2)
    if len(y):
        for _ in range(CALIBRATION_STEPS):
            p = expit(x @ w)
            step = np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2), x.T @ (y - p))
            w += step
            if np.abs(step).max() < 1e-10:
                break

    def log_loss(weights):
        p = np.clip(expit(x @ weights), 1e-12, 1 - 1e-12)
        return _r(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) if len(y) else None

    bins = []
    for lo, hi in zip(CALIBRATION_BINS[:-1], CALIBRATION_BINS[1:]):
        m = (t >= lo) & ((t < hi) if hi < 1 else (t <= hi))
        if m.any():
            bins.append({
                "from": lo,
                "to": hi,
                "labels": int(m.sum()),
                "stated": _r(t_clipped[m].mean()),
                "right": _r(y[m].mean()),
            })
    return {
        "labels": len(y),
        "right": int(y.sum()),
        "log_loss_stated": log_loss(identity),
        "refit": [_r(v) for v in w],
        "log_loss_refit": log_loss(w),
        "bins": bins,
    }


def walls_evaluation(walls_dir: Path | None = None) -> dict:
    """Held-out wall log loss per quarter against the scoring table and (if present) the table as downloaded."""
    C = city()
    folder = Path(walls_dir or runs.WALLS_DIR)
    line = C.table[C.a] != C.table[C.b]
    scoring = {}
    for k, q in enumerate(paths.QUARTERS):
        held = C.known[C.a] & C.known[C.b] & (C.quarter[C.a] == k) & (C.quarter[C.b] == k)
        p = np.clip(expit(base_wall_odds(q, folder)[held]), PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
        scoring[q] = _r(-np.mean(np.where(line[held], np.log(p), np.log(1 - p))))
    out: dict = {"held_out_log_loss": scoring}
    f = folder / "evaluation.json"
    if f.is_file():
        ev = json.loads(f.read_text())
        out.update(model=ev.get("model", "WallMapNet"), features=ev.get("features"))
        if all(isinstance(v, dict) and v.get("held_out_log_loss") is not None for v in ev.get("quarters", {}).values()):
            out["held_out_log_loss_table_as_downloaded"] = {q: v["held_out_log_loss"] for q, v in ev["quarters"].items()}
    return out


def build_report(
    run: str,
    placement_summary: dict,
    hole_causes: dict,
    walls_dir: Path | None = None,
    folder: Path | None = None,
) -> dict:
    """Build deterministic evaluation report dict for `run` on April 2000."""
    C = city()
    folder = Path(folder or runs.assemble_dir(run))
    codes = load_run(run, folder)
    errors = data_error_lots(folder)
    wrong = C.scored & (codes != C.table)
    biggest = incidents(codes)["biggest"]
    return {
        "run": run,
        "measures": {
            "data_errors_left_out": six_measures(codes, errors),
            "every_lot": six_measures(codes, np.zeros(C.n, bool)),
        },
        "data_errors": {"parcels": int(errors.sum())},
        "wrong_lots_by_quarter": {
            q: int(n) for q, n in zip(paths.QUARTERS, np.bincount(C.quarter[wrong], minlength=4))
        },
        "largest_incidents": [
            {"lots": int(n), "table": t, "solved": r, "blocks": list(blocks)} for n, t, r, blocks in biggest
        ],
        "holes_by_cause": {c: int(n) for c, n in sorted(hole_causes.items())},
        "walls": walls_evaluation(walls_dir),
        "placement": _rounded(placement_summary),
        "top_reading_calibration": top_reading_calibration(),
    }


def _value(key: str, v) -> str:
    if v is None:
        return "–"
    return f"{v:.1%}" if key in ("lines_drawn", "drawn_are_table_lines", "labels_right") else f"{v:,}"


def markdown(report: dict) -> str:
    """Render `report` as Markdown."""
    left_out, every = report["measures"]["data_errors_left_out"], report["measures"]["every_lot"]
    de = report["data_errors"]
    out = [
        f"# The 2000 solve: run {report['run']}",
        "",
        "Every lot takes its code from the solve that held its quarter out; scored against the April 2000 table "
        "with its by-eye corrections.",
        "",
        f"| Measure | This run ({de['parcels']:,} data errors left out) | This run, every lot |",
        "|---|---|---|",
    ]
    for key, name in MEASURES.items():
        out.append(f"| {name} | {_value(key, left_out[key])} | {_value(key, every[key])} |")
    out += [
        "",
        f"- By length: lines drawn {left_out['lines_drawn_by_length']:.1%}, drawn that are table lines "
        f"{left_out['drawn_are_table_lines_by_length']:.1%} (data errors left out).",
        f"- Labels: {left_out['zoning_labels']:,} zoning labels; all labels right "
        f"{left_out['all_labels_right']:.1%} of {left_out['all_labels']:,}.",
        f"- Holes: {left_out['hole_ft']:,.0f} ft; missed runs over 100 ft: {left_out['missed_runs_over_100_ft']:,} "
        f"({left_out['missed_run_miles']:.1f} mi).",
        f"- Incidents of 100+ lots: {left_out['incidents_of_100_lots']} holding {left_out['lots_in_them']:,} lots.",
        "- Wrong lots by quarter: " + ", ".join(f"{q} {n:,}" for q, n in report["wrong_lots_by_quarter"].items()) + ".",
        "",
        "## The largest incidents",
        "",
        "| Lots | Table | Solved | Blocks |",
        "|---|---|---|---|",
    ]
    out += [
        f"| {i['lots']:,} | {i['table']} | {i['solved'] or '(none)'} | {', '.join(i['blocks'])} |"
        for i in report["largest_incidents"]
    ]
    out += ["", "## Holes by cause (data errors counted)", ""]
    out += [f"- {c}: {n}" for c, n in report["holes_by_cause"].items()] or ["- none"]
    walls = report["walls"]
    fitted = "held_out_log_loss_table_as_downloaded" in walls
    out += ["", "## The walls", ""]
    if "model" in walls:
        out += [f"Model: {walls['model']}.", ""]
    out += [
        "Held-out log loss per quarter, on the pairs with both lots known and in the quarter:",
        "",
        "| Quarter | Against the scoring table |"
        + (" Against the table as downloaded (the fit's target) |" if fitted else ""),
        "|---|---|" + ("---|" if fitted else ""),
    ]
    for q, v in walls["held_out_log_loss"].items():
        out.append(
            f"| {q} | {v:.4f} |"
            + (f" {walls['held_out_log_loss_table_as_downloaded'][q]:.4f} |" if fitted else "")
        )
    placed = report["placement"]
    out += ["", "## The placement", "", f"`{json.dumps(placed)}`"]
    cal = report["top_reading_calibration"]
    ll_st = f"{cal['log_loss_stated']:.4f}" if cal["log_loss_stated"] is not None else "n/a"
    ll_rf = f"{cal['log_loss_refit']:.4f}" if cal["log_loss_refit"] is not None else "n/a"
    out += [
        "",
        "## Label trust calibration",
        "",
        f"Held-out `ZoneSpotter` top readings ({cal['labels']:,} labels, {cal['right']:,} right): "
        f"stated log loss {ll_st}; refitted logit = {cal['refit'][0]:.3f} + {cal['refit'][1]:.3f} logit(p), "
        f"log loss {ll_rf}.",
        "",
        "| Trust | Labels | Stated | Right |",
        "|---|---|---|---|",
    ]
    out += [
        f"| {b['from']}–{b['to']} | {b['labels']:,} | {b['stated']:.1%} | {b['right']:.1%} |"
        for b in cal["bins"]
    ]
    return "\n".join(out) + "\n"


def write_report(report: dict, folder: Path | None = None) -> None:
    folder = Path(folder or runs.assemble_dir(report["run"]))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (folder / "report.md").write_text(markdown(report))
