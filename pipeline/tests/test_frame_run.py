"""The frame stage (`frame.run`): one small page end to end with a hand-made model, and model staleness."""
import dataclasses
import json

import numpy as np
from PIL import Image
from synthetic_frame import measured_model

from sfzmaps.frame import blocks, corners, learned, run
from sfzmaps.frame.geometry import Canvas

H, W, ROWS, COLS = 300, 240, 30, 24          # a small page on a coarse network grid (10 px patches)
BETA = {"top": -120.0, "bottom": -125.0, "left": -95.0, "right": -100.0}


def test_the_stage_writes_the_cut_placement_reads(tmp_path):
    # a frame turned 0.5 degrees, map inside, the network sure of it: outside.png deletes outside the frame,
    # erased.png keeps the page inside it
    cv = Canvas.page(0.5, H, W)
    y, x = np.mgrid[0:H, 0:W]
    u, v = cv.uv(x, y)
    inside = (v >= BETA["top"]) & (-v >= BETA["bottom"]) & (u >= BETA["left"]) & (-u >= BETA["right"])
    lum = np.where(inside, 0.9, 0.3).astype(np.float32)
    page = tmp_path / "work" / "s" / "p" / "page.png"
    page.parent.mkdir(parents=True)
    Image.fromarray(np.round(lum * 255).astype(np.uint8)).save(page)
    py, px = np.mgrid[0:ROWS, 0:COLS]
    pu, pv = cv.uv((px + 0.5) * W / COLS - 0.5, (py + 0.5) * H / ROWS - 0.5)
    d = np.minimum.reduce([pv - BETA["top"], -pv - BETA["bottom"], pu - BETA["left"], -pu - BETA["right"]])
    t = np.clip(d / (W / COLS), -1, 1)
    z = np.stack([6 * t, -6 * t, np.full(t.shape, -6.0)]).astype(np.float32)
    model = measured_model()
    job = run.PageJob(sid=("s", "p"), page=page, zs=(z,), temperature=1.0, maps=1,
                      bounds=blocks.BlockBounds((0.0, 0.0), (0.0, 0.0)), chances=learned.Chances(ink=(0.0, 1.0)),
                      border=model)
    [pp] = run.pass_page(run.PassJob(job, ((model, float(max(H, W))),)))
    job = dataclasses.replace(job, page_pass=pp, year_corners=corners.year_corners([pp.corners], model))
    run._decide(job, run.PARAMS, tmp_path / "out")
    d = run.sheet_dir(tmp_path / "out", ("s", "p"))
    with Image.open(d / run.OUTSIDE_PNG) as im:
        deleted = np.asarray(im.convert("L")) != 0
    assert (deleted != ~inside).mean() < 2 * (H + W) * (W / COLS) / (H * W)   # wrong only along the edge, a patch
    with Image.open(d / run.ERASED_PNG) as im:
        erased = np.asarray(im)
    assert (erased[~deleted] == np.round(lum * 255).astype(np.uint8)[~deleted]).all()


def test_an_old_model_is_stale(tmp_path):
    (tmp_path / run.MODEL_DIR).mkdir()
    (tmp_path / run.MODEL_DIR / run.BORDER_ROWS).write_bytes(b"")
    new = {"chances": {"ink": [0.0, 1.0], "fitted_on": {}}, "border": measured_model().to_json()}
    assert run._chances_stale(tmp_path, new) is None and run._border_stale(tmp_path, new) is None
    old = json.loads(json.dumps(new))
    old["chances"]["rule"] = [-6.0, 2.0, 1.5]          # the rule-line curve
    old["border"]["fit_side"] = None                    # a side-picking family
    assert run._chances_stale(tmp_path, old) and run._border_stale(tmp_path, old)
