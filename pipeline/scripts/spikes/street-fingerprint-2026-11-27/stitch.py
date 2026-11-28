"""SPIKE (2026-11-27): every placed sheet of a series warped onto one north-up picture of today's map.

Each sheet's page (after the frame cut) is warped by its fingerprint placement
(data/place/street-fingerprint/<kind>/<series>/<sheet>/transform.json, the first of KINDS that has one:
placed_agree (sheets agreed at their shared crossings), else placed_lines, else placed).  Where sheets overlap
the darker px wins (ink over paper).  When the kinds include placed_tiled or placed_agree, a series whose
agree_series.py set is cut short mid-write is refused (series_set.whole_set).

The warp is worked out on a coarse grid (every GRID px of the picture) and filled in between; the error of that
against the exact warp is measured on every sheet, printed, and kept in the sidecar.

Three pictures and a sidecar, in stitched/:
  <series>_stitched{tag}.jpg              the scans alone
  <series>_stitched_lines{tag}.jpg        the same with today's block lines (the year's lots merged by block)
                                          drawn thin in red on top
  <series>_stitched_lines_small{tag}.jpg  that one shrunk to 1,800 px on its long side
  <series>_stitched{tag}.json             x0, y1, ft, W, H; "kinds": which folder each sheet came from; "stale":
                                          the sheets whose used transform is older than one of a later kind (also
                                          printed as a warning); "grid_error_px": per sheet, the coarse grid's
                                          worst error against the exact warp in page px ("worst", null when no
                                          sampled px has a finite warp) and how many sampled px have one
                                          ("sampled")

usage: stitch.py SERIES [FT_PER_PX] [--kinds a,b,c] [--tag NAME]   (tag NAME gives "_NAME" in the file names)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import run_series  # noqa: E402
from series_set import FOLDERS, whole_set  # noqa: E402
from sfzmaps.place import inputs, measures  # noqa: E402
from sfzmaps.transform import SheetTransform  # noqa: E402

GRID = 16                  # engineering: the warp is exact every GRID px (its error against the exact warp is
                           # printed and kept in the sidecar)
MARGIN_FT = 500.0          # engineering: blank border around the sheets


KINDS = ("placed_agree", "placed_lines", "placed")   # result folders, first with a transform.json wins


def newer_than_used(found: list) -> list:
    """found: [(kind, transform file)] in precedence order; the first is the one used.  The later ones whose file is
    NEWER than the used one: a rerun of a lower-precedence step that the used placement now hides."""
    if not found:
        return []
    used = found[0][1].stat().st_mtime
    return [(kind, f) for kind, f in found[1:] if f.stat().st_mtime > used]


def grid_error(err: np.ndarray) -> tuple[dict, str]:
    """The coarse grid's error against the exact warp at the sampled px whose warp is finite (page px): the
    sidecar's entry and the printed text.  With no such px there is no worst: None, and the text says so."""
    if not len(err):
        return {"worst": None, "sampled": 0}, "worst none: no sampled px has a finite warp"
    return ({"worst": float(err.max()), "sampled": int(len(err))},
            f"worst {err.max():.3f} page px of {len(err)} sampled")


def main(series: str, ft: float, kinds: tuple = KINDS, tag: str = "") -> None:
    if set(kinds) & set(FOLDERS):              # reads agree_series.py's set: refuse one cut short mid-write
        whole_set(series, sheetdata.OUT)
    todo, skipped = run_series.sheets_of(series)
    placed, stale = [], {}
    for sid in todo:
        found = [(kind, sheetdata.OUT / kind / sid / "transform.json") for kind in kinds]
        found = [(kind, f) for kind, f in found if f.exists()]
        if not found:
            print(f"{sid}: no placement, left out")
            continue
        kind, f = found[0]
        for k2, f2 in newer_than_used(found):
            print(f"WARNING stale placement: {sid} is drawn from {kind} ({f}), but {k2} ({f2}) is newer; "
                  f"the {k2} file is hidden behind an older one", flush=True)
            stale.setdefault(sid, []).append([kind, str(f), k2, str(f2)])
        page = inputs.erased_page(*sid.split("/"))
        T = SheetTransform.from_json(json.loads(f.read_text()))
        p = measures.Today(T, page.shape[:2])
        h, w = page.shape[:2]
        c = np.asarray(p.to_world(np.array([[0, 0], [w, 0], [w, h], [0, h]], float)))
        placed.append((sid, kind, page, p, c))
    if not placed:
        raise SystemExit(f"{series}: no sheet has a placement in {', '.join(kinds)}")
    corners = np.vstack([c for *_, c in placed])
    x0, y1 = corners[:, 0].min() - MARGIN_FT, corners[:, 1].max() + MARGIN_FT
    W = int((corners[:, 0].max() + MARGIN_FT - x0) / ft)
    H = int((y1 - (corners[:, 1].min() - MARGIN_FT)) / ft)
    canvas = np.full((H, W), 255, np.uint8)
    rng = np.random.default_rng(0)
    grid_errors = {}
    for sid, kind, page, p, c in placed:
        t0 = time.perf_counter()
        c0 = max(0, int((c[:, 0].min() - x0) / ft))
        c1 = min(W, int((c[:, 0].max() - x0) / ft) + 2)
        r0 = max(0, int((y1 - c[:, 1].max()) / ft))
        r1 = min(H, int((y1 - c[:, 1].min()) / ft) + 2)
        gx = np.arange(c0, c1 + GRID, GRID)
        gy = np.arange(r0, r1 + GRID, GRID)
        GX, GY = np.meshgrid(gx, gy)
        q = np.asarray(p.to_page(np.c_[x0 + GX.ravel() * ft, y1 - GY.ravel() * ft]), np.float32)
        q = q.reshape(len(gy), len(gx), 2)
        # every output px's place between the grid's nodes
        X, Y = np.meshgrid((np.arange(c0, c1) - c0) / GRID, (np.arange(r0, r1) - r0) / GRID)
        mx = cv2.remap(q[..., 0], X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR)
        my = cv2.remap(q[..., 1], X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR)
        # the coarse grid's error against the exact warp, at 2,000 random px of this sheet's box
        ix, iy = rng.integers(0, c1 - c0, 2000), rng.integers(0, r1 - r0, 2000)
        exact = np.asarray(p.to_page(np.c_[x0 + (ix + c0) * ft, y1 - (iy + r0) * ft]), float)
        ok = np.isfinite(exact).all(1) & np.isfinite(mx[iy, ix])
        err = np.hypot(mx[iy, ix][ok] - exact[ok, 0], my[iy, ix][ok] - exact[ok, 1])
        grid_errors[sid], err_text = grid_error(err)
        warped = cv2.remap(page, mx, my, cv2.INTER_AREA if ft > 6 else cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        canvas[r0:r1, c0:c1] = np.minimum(canvas[r0:r1, c0:c1], warped)
        print(f"{sid:28s} ({kind}) warped in {time.perf_counter() - t0:.1f} s; coarse grid against exact: "
              f"{err_text}", flush=True)
    out = sheetdata.OUT / "stitched"
    out.mkdir(parents=True, exist_ok=True)
    plain = out / f"{series}_stitched{tag}.jpg"
    cv2.imwrite(str(plain), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    t0 = time.perf_counter()
    img = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    lots = inputs._year_lots(series)
    area = shapely.box(x0, y1 - H * ft, x0 + W * ft, y1)
    near = lots[lots.intersects(area)]
    for g in near.dissolve(by="block_num").geometry:
        for ring in shapely.get_parts(shapely.boundary(g)):
            xy = shapely.get_coordinates(ring)
            px = np.c_[(xy[:, 0] - x0) / ft, (y1 - xy[:, 1]) / ft]
            cv2.polylines(img, [np.round(px * 16).astype(np.int32)], False, (0, 0, 230), 1, cv2.LINE_AA, 4)
    lined = out / f"{series}_stitched_lines{tag}.jpg"
    cv2.imwrite(str(lined), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    small = out / f"{series}_stitched_lines_small{tag}.jpg"
    k = 1800 / max(img.shape[:2])
    cv2.imwrite(str(small), cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out / f"{series}_stitched{tag}.json").write_text(json.dumps(
        {"x0": float(x0), "y1": float(y1), "ft": ft, "W": W, "H": H, "kinds": {s: kd for s, kd, *_ in placed},
         "stale": stale, "grid_error_px": grid_errors}))
    print(f"today's block lines drawn in {time.perf_counter() - t0:.1f} s; {W} x {H} px at {ft} ft per px\n{plain}\n"
          f"{lined}\n{small}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="every placed sheet of a series warped onto one picture of today's map")
    ap.add_argument("series")
    ap.add_argument("ft_per_px", nargs="?", type=float, default=6.0)
    ap.add_argument("--kinds", default=",".join(KINDS), help="result folders in precedence order, comma separated")
    ap.add_argument("--tag", default="", help='NAME gives "_NAME" in the file names')
    a = ap.parse_args()
    main(a.series, a.ft_per_px, tuple(a.kinds.split(",")), "_" + a.tag if a.tag else "")
