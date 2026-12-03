"""Measure how the frame network reads the printed rules just outside each labelled frame side (read-only).

For the synthetic frame tests (`tests/synthetic_frame.RULE_READING`): on every training page that has held-out
("dev") logits and a training label (`inputs/frame-labels`, never the test labels), the network's chances are
`run.chances` of the dev logits at the model's temperature (no long-line curve). For each labelled side, over the
middle half of the label's extent along it (away from fillets and corner boxes), every page column (top, bottom) or
row (left, right) is walked outward from the labelled edge to the page edge; the runs of rule px
(`rules.rule_labels`) met are numbered 1 (innermost), 2, ...  Per side: the ink-weighted mean of p1 + p2 over the
run-1 px (the innermost rule) and over the later runs (the rules further out), and the median gap from the label edge
to run 1. Printed: per page, then the medians, robust sds (MAD / Phi^-1(3/4)), quantiles and counts.

Usage (from pipeline/):
    uv run python scripts/frame_rule_readings.py PIPELINE_DIR [--processes N]

PIPELINE_DIR is the pipeline folder whose frame model is measured: its `data/frame/model/` (model.json,
dev_logits.npz) and its scans in `data/work/`. Nothing is written.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import norm

from sfzmaps.frame import data, rules, run

SIDES = ("top", "bottom", "left", "right")


def _side_readings(lum: np.ndarray, out: np.ndarray, lab: np.ndarray, label: np.ndarray, side: str) -> dict:
    """One labelled side: per walked column the rule runs outward of the label edge, pooled by run number."""
    ink = 1.0 - lum.astype(np.float64)
    rule = lab > 0
    ys, xs = np.nonzero(label)
    lo, hi = (xs.min(), xs.max()) if side in ("top", "bottom") else (ys.min(), ys.max())
    q = (hi - lo) // 4  # the middle half of the side
    acc = {1: [0.0, 0.0], 2: [0.0, 0.0]}
    n_cols = n_rule = 0
    gaps = []
    for c in range(lo + q, hi - q + 1):
        line = label[:, c] if side in ("top", "bottom") else label[c, :]
        idx = np.flatnonzero(line)
        if len(idx) == 0:
            continue
        n_cols += 1
        path = np.arange(idx[0] - 1, -1, -1) if side in ("top", "left") else np.arange(idx[-1] + 1, len(line))
        if len(path) == 0:
            continue
        sel = (path, c) if side in ("top", "bottom") else (c, path)
        r, k, o = rule[sel], ink[sel], out[sel]
        if not r.any():
            continue
        n_rule += 1
        start = r & ~np.r_[False, r[:-1]]
        runid = np.cumsum(start) * r
        gaps.append(int(np.flatnonzero(start)[0]))
        for which, m in ((1, runid == 1), (2, runid >= 2)):
            acc[which][0] += float((k[m] * o[m]).sum())
            acc[which][1] += float(k[m].sum())
    reading = {w: (a / b if b > 0 else None) for w, (a, b) in acc.items()}
    return dict(side=side, cols=n_cols, with_rule=n_rule, gap=float(np.median(gaps)) if gaps else None,
                inner=reading[1], outer=reading[2])


def _page(args) -> list[dict]:
    root, series, sheet = args
    polys = data.load_label(series, sheet)
    if len(polys) != 1:
        return []
    model = root / "data" / "frame" / run.MODEL_DIR
    with np.load(model / run.DEV_LOGITS) as zz:
        z = zz[f"{series}/{sheet}"]
    temperature = float(json.loads((model / "model.json").read_text())["temperature"])
    lum = data.load_luminance(data.page_path(series, sheet, work=root / "data" / "work"))
    p = run.chances([z[s] for s in range(z.shape[0])], lum.shape, temperature)
    out = (p[1] + p[2]).astype(np.float64)
    del p
    lab, _ = rules.rule_labels(lum)
    label = data.map_mask(polys, lum.shape).astype(bool)
    rows = [dict(series=series, sheet=sheet, **_side_readings(lum, out, lab, label, s)) for s in SIDES]
    print(series, sheet, " ".join(
        f"{r['side'][0]}:{r['with_rule']}/{r['cols']} in={r['inner'] if r['inner'] is None else round(r['inner'], 3)}"
        f" out={r['outer'] if r['outer'] is None else round(r['outer'], 3)}" for r in rows), flush=True)
    return rows


def _summary(name: str, x: np.ndarray) -> str:
    med = float(np.median(x))
    rsd = float(np.median(np.abs(x - med)) / norm.ppf(0.75))
    p5, p25, p75, p95 = np.percentile(x, [5, 25, 75, 95])
    return (f"{name}: n {len(x)} median {med:.3f} robust sd {rsd:.3f} p5 {p5:.3f} p25 {p25:.3f} p75 {p75:.3f} "
            f"p95 {p95:.3f}; share at or below even odds {np.mean(x <= 0.5):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pipeline_dir", type=Path)
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args()
    root = a.pipeline_dir.resolve()
    with np.load(root / "data" / "frame" / run.MODEL_DIR / run.DEV_LOGITS) as zz:
        dev = sorted(tuple(k.split("/", 1)) for k in zz.files)
    train = set(data.labelled_sheets())
    todo = [(root, s, h) for s, h in dev if (s, h) in train]
    print(f"{len(dev)} sheets with dev logits, {len(todo)} with a training label", flush=True)
    with Pool(a.processes) as pool:
        rows = [r for rs in pool.map(_page, todo, chunksize=1) for r in rs]
    ruled = [r for r in rows if r["inner"] is not None]
    print(f"sides {len(rows)}, with a rule outward {len(ruled)}, on {len({(r['series'], r['sheet']) for r in ruled})}"
          " pages")
    gaps = np.array([r["gap"] for r in ruled])
    print("gap from the labelled edge to the innermost rule (px): median %.0f p5 %.0f p95 %.0f max %.0f"
          % (np.median(gaps), *np.percentile(gaps, [5, 95]), gaps.max()))
    print(_summary("innermost rule reading", np.array([r["inner"] for r in ruled])))
    print(_summary("outer rules reading", np.array([r["outer"] for r in ruled if r["outer"] is not None])))


if __name__ == "__main__":
    main()
