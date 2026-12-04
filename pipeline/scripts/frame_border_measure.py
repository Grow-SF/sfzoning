"""Measure the frame decision's border model on the training frames (read-only; Task 5 of the frame-from-border plan).

On every training page that has held-out ("dev") logits and a training label (`inputs/frame-labels`, never the test
labels), the network's chances are `run.chances` of the dev logits at the model's temperature (no long-line curve);
`measure.page_measure` reads the page (one per worker), and `measure.fit_border_model` fits the model on them all,
each page's fold (`model.json` "folds") its group for the held-out choice of each family's count. Printed:

- the border model (every family, share, count and size) and what it was fitted on, as JSON;
- the label reading on every training label (its kinds and sizes; the labels without dev logits too): the corner
  counts, the fillet radii and the box depths, and the correlation of a box's two depths (log shares of the page's
  long side), with how many boxes it rests on;
- the runs of the hand's side the network does not hold: per labelled framed side (its own stretch, away from the
  label's corner shapes), each page's border points fitted to their rectangle with the measured side family
  (`border.fit_rectangle`), the runs of columns along the side with no border point the rectangle puts on that side
  (the points there are "elsewhere"; a point holds the columns either side of it), runs that reach either end of the
  stretch left out; lengths in px and in
  network patches (the page's long side / `layout.LONG_PATCHES`).

Usage (from pipeline/):
    uv run python scripts/frame_border_measure.py PIPELINE_DIR [--processes N] [--measures OUT.npz] [--from IN.npz]

PIPELINE_DIR is the pipeline folder whose frame model is measured: its `data/frame/model/` (model.json,
dev_logits.npz) and its scans in `data/work/`. Nothing is written there; `--measures` saves the page measures
(`measure.save_measures`) wherever it points, and `--from` fits on measures saved so (the pages are not read again).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker (set before numpy loads its BLAS)

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

from sfzmaps.frame import data, layout, measure, run  # noqa: E402
from sfzmaps.frame.border import fit_rectangle  # noqa: E402
from sfzmaps.frame.geometry import SIDES  # noqa: E402


def _page(args) -> measure.PageMeasure | None:
    root, series, sheet, fold = args
    polys = data.load_label(series, sheet)
    if len(polys) != 1:
        return None
    model = root / "data" / "frame" / run.MODEL_DIR
    with np.load(model / run.DEV_LOGITS) as zz:
        z = zz[f"{series}/{sheet}"]
    temperature = float(json.loads((model / "model.json").read_text())["temperature"])
    lum = data.load_luminance(data.page_path(series, sheet, work=root / "data" / "work"))
    p = run.chances([z[s] for s in range(z.shape[0])], lum.shape, temperature)
    pm = measure.page_measure((series, sheet), fold, p, polys[0], lum)
    print(series, sheet, "fold", fold, {"/".join(c): cl.kind for c, cl in pm.label.corners.items()}, flush=True)
    return pm


def _label(args) -> dict | None:
    root, series, sheet = args
    polys = data.load_label(series, sheet)
    if len(polys) != 1:
        return None
    lum = data.load_luminance(data.page_path(series, sheet, work=root / "data" / "work"))
    return _label_row((series, sheet), measure.label_frame(polys[0], lum.shape, lum), lum.shape)


def _label_row(sid, lf: measure.LabelFrame, shape) -> dict:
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
    """Lengths (px) of the runs of columns along each labelled framed side with no border point the page's fitted
    rectangle puts on that side, runs reaching either end of the side's stretch left out."""
    pts = m.points.astype(np.float64)
    fit = fit_rectangle(pts, m.shape, point_side)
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
        # each point holds the columns either side of its along position (a tilted side's pixel chain steps more than
        # 1 px along at a diagonal step, so rounding each point to one column leaves 1-px holes the border fills)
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


def _family_json(f) -> dict | None:
    return None if f is None else dict(scale=f.scale, weights=list(f.weights), means=list(f.means), sds=list(f.sds))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pipeline_dir", type=Path)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--measures", type=Path, default=None)
    ap.add_argument("--from", dest="saved", type=Path, default=None)
    a = ap.parse_args()
    root = a.pipeline_dir.resolve()
    mdir = root / "data" / "frame" / run.MODEL_DIR
    folds = {tuple(sid): k for k, f in enumerate(json.loads((mdir / "model.json").read_text())["folds"]) for sid in f}
    with np.load(mdir / run.DEV_LOGITS) as zz:
        dev = sorted(tuple(k.split("/", 1)) for k in zz.files)
    train = sorted(data.labelled_sheets())
    todo = [(root, s, h, folds[(s, h)]) for s, h in dev if (s, h) in set(train) and (s, h) in folds]
    print(f"{len(dev)} sheets with dev logits, {len(todo)} with a training label and a fold", flush=True)
    with Pool(a.processes) as pool:
        if a.saved is not None:
            measures = measure.load_measures(a.saved)
        else:
            measures = [m for m in pool.map(_page, todo, chunksize=1) if m is not None]
        measured = {m.sid for m in measures}
        rest = [(root, s, h) for s, h in train if (s, h) not in measured]
        labels = [_label_row(m.sid, m.label, m.shape) for m in measures]
        labels += [r for r in pool.map(_label, rest, chunksize=1) if r is not None]
    if a.measures is not None:
        measure.save_measures(a.measures, measures)
    model = measure.fit_border_model(measures)
    print("BORDER MODEL", json.dumps({
        k: (_family_json(getattr(model, k)) if k not in ("edge_share", "corner_counts", "fitted_on")
            else getattr(model, k))
        for k in ("point_side", "point_box", "point_arc", "fit_side", "fit_box", "fit_arc", "edge_share",
                  "corner_counts", "box_depth", "radius", "fitted_on")}, indent=1, default=float))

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
