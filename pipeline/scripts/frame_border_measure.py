"""Fit and print the frame decision's border model on the training frames, as `run.fit_border` does (read-only).

Pages: every training sheet (`inputs/frame-labels`) with dev logits and a fold in the frame model. Prints:
- the border model and its `fitted_on`, as JSON;
- every training label's reading: corner counts, fillet radii, box depths and the correlation of a box's two depths;
- the runs along each labelled framed side with no border point the fitted rectangle puts on that side (runs reaching
  either end left out), in px and in network patches (long side / `layout.LONG_PATCHES`).

Usage (from pipeline/):
    uv run python scripts/frame_border_measure.py PIPELINE_DIR [--processes N] [--measures OUT.npz] [--from IN.npz]

PIPELINE_DIR holds `data/frame/model/` (model.json, dev_logits.npz) and the scans in `data/work/`; nothing is
written there. `--measures` saves the page measures (`measure.save_measures`); `--from` fits on saved measures
instead of reading the pages. `--processes` sets `run.PROCESSES`.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker (set before numpy loads its BLAS)

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

from sfzmaps.frame import data, layout, measure, run  # noqa: E402
from sfzmaps.frame.border import side_shares  # noqa: E402
from sfzmaps.frame.geometry import SIDES  # noqa: E402


def measured(frame: Path, work: Path, labels: Path) -> list[measure.PageMeasure]:
    """`run.measure_borders` of every training sheet (labels under `labels`) with dev logits and a fold in the frame
    model under `frame`, scans under `work`."""
    meta = json.loads((frame / run.MODEL_DIR / "model.json").read_text())
    dev = run.load_dev_logits(frame)
    train = set(data.labelled_sheets(labels))
    folded = {tuple(s) for f in meta["folds"] for s in f}
    todo = [sid for sid in sorted(dev) if sid in train and sid in folded]
    print(f"{len(dev)} sheets with dev logits, {len(todo)} with a training label and a fold", flush=True)
    return run.measure_borders(run.border_jobs(todo, dev, float(meta["temperature"]), meta["folds"], work, labels))


def _label(args) -> dict | None:
    """`_label_row` of one sheet's label read on its scan; None unless it has exactly one outline."""
    root, series, sheet = args
    polys = data.load_label(series, sheet, root=data.LABELS)
    if len(polys) != 1:
        return None
    lum = data.load_luminance(data.page_path(series, sheet, work=root / "data" / "work"))
    return _label_row((series, sheet), measure.label_frame(polys[0], lum.shape, lum), lum.shape)


def _label_row(sid, lf: measure.LabelFrame, shape) -> dict:
    """A label's page-edge count and per corner its kind, radius or depths (px and log share of the long side)."""
    long_side = float(max(shape))
    out = dict(sid=sid, edges=sum(lf.edge.values()), corners={})
    for c, cl in lf.corners.items():
        q = dict(kind=cl.kind)
        if cl.kind == "fillet":
            q["radius"] = cl.radius
            q["log_share"] = math.log(cl.radius / long_side)
        elif cl.kind == "box":
            q["depth"] = {s: cl.box.inner[s] - lf.rect.beta[s] for s in c}
            q["log_share"] = [math.log(q["depth"][s] / long_side) for s in c]
        out["corners"]["/".join(c)] = q
    return out


def _runs(m: measure.PageMeasure, point_side) -> list[float]:
    """Lengths (px) of the runs along each labelled framed side with no border point that the page's rectangle
    (`PageMeasure.rect`, the decision's) puts on that side (`border.side_shares`); runs reaching either end of the
    side's stretch (away from corner shapes) left out. None for a page with no rectangle."""
    if m.rect is None:
        return []
    pts = m.points.astype(np.float64)
    fit = side_shares(pts, m.rect, point_side)
    owner = np.argmax(fit.resp, axis=1)
    part, side = measure._parts(m.label, pts[:, 0], pts[:, 1])
    al = measure._along(m.label.rect, pts[:, 0], pts[:, 1])
    dens = measure._densify(m.outline)
    dpart, dside = measure._parts(m.label, dens[:, 0], dens[:, 1])
    dal = measure._along(m.label.rect, dens[:, 0], dens[:, 1])
    out = []
    for k, s in enumerate(SIDES):
        if m.label.edge[s]:
            continue
        stretch = dal[s][(dpart == 0) & (dside == k)]
        if len(stretch) == 0:
            continue
        lo, hi = int(math.ceil(stretch.min())), int(math.floor(stretch.max()))
        if hi <= lo:
            continue
        held = np.zeros(hi - lo + 1, bool)
        mine = (part == 0) & (side == k) & (owner == k)
        # each point holds the columns either side of it: a tilted side's diagonal steps would leave 1 px holes
        for cols in (np.floor(al[s][mine]), np.ceil(al[s][mine])):
            cols = cols.astype(np.int64) - lo
            held[cols[(cols >= 0) & (cols <= hi - lo)]] = True
        edges = np.flatnonzero(np.diff(np.r_[1, held.astype(np.int8), 1]))  # starts and ends of the unheld runs
        for a, b in zip(edges[::2], edges[1::2]):
            if a > 0 and b < len(held):
                out.append(float(b - a))
    return out


def _summary(name: str, x) -> str:
    x = np.asarray(x, np.float64)
    if len(x) == 0:
        return f"{name}: none"
    med = float(np.median(x))
    rsd = float(np.median(np.abs(x - med)) / norm.ppf(0.75))
    p5, p25, p75, p95 = np.percentile(x, [5, 25, 75, 95])
    return (f"{name}: n {len(x)} median {med:.3f} robust sd {rsd:.3f} p5 {p5:.3f} p25 {p25:.3f} p75 {p75:.3f} "
            f"p95 {p95:.3f} max {x.max():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pipeline_dir", type=Path)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--measures", type=Path, default=None)
    ap.add_argument("--from", dest="saved", type=Path, default=None)
    a = ap.parse_args()
    root = a.pipeline_dir.resolve()
    run.PROCESSES = a.processes
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.saved is not None:
        measures = measure.load_measures(a.saved)
    else:
        measures = measured(root / "data" / "frame", root / "data" / "work", data.LABELS)
    done = {m.sid for m in measures}
    rest = [(root, s, h) for s, h in sorted(data.labelled_sheets(data.LABELS)) if (s, h) not in done]
    labels = [_label_row(m.sid, m.label, m.shape) for m in measures]
    with Pool(a.processes) as pool:
        labels += [r for r in pool.map(_label, rest, chunksize=1) if r is not None]
    if a.measures is not None:
        measure.save_measures(a.measures, measures)
    model = measure.fit_border_model(measures)
    print("BORDER MODEL", json.dumps(model.to_json(), indent=1, default=float))

    kinds = {}
    radii, pairs = [], []
    for r in labels:
        for c, q in r["corners"].items():
            kinds[q["kind"]] = kinds.get(q["kind"], 0) + 1
            if q["kind"] == "fillet":
                radii.append(q["radius"])
            elif q["kind"] == "box":
                pairs.append(q["log_share"])
                print("box", r["sid"], c, {s: round(v, 1) for s, v in q["depth"].items()})
    print(f"LABELS {len(labels)}: corners {kinds}, page-edge sides {sum(r['edges'] for r in labels)} of "
          f"{4 * len(labels)}")
    print(_summary("fillet radius (px)", radii))
    if len(pairs) > 2:
        pr = np.array(pairs)
        rho = float(np.corrcoef(pr[:, 0], pr[:, 1])[0, 1])
        print(f"box depths (log share, across s1 vs across s2): n {len(pr)} boxes, correlation {rho:.3f}; "
              f"the correlation's sampling sd at n boxes is about {1 / math.sqrt(len(pr) - 1):.2f}")
    else:
        print(f"box depths: {len(pairs)} boxes, too few for a correlation")

    runs, patches = [], []
    for m in measures:
        for x in _runs(m, model.point_side):
            runs.append(x)
            patches.append(x * layout.LONG_PATCHES / max(m.shape))
    print(_summary("runs of a framed side the border does not hold (px)", runs))
    print(_summary("the same in network patches", patches))


if __name__ == "__main__":
    main()
