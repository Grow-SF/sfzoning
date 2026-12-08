"""A synthetic map page with a known frame and the measured corner model, for the corner tests.

The frame is turned by `phi` degrees about the page centre; with (u, v) the turned coordinates of a pixel's centre,
each side keeps the pixels whose inward distance e from its line is >= 0 (top: e = v - beta, bottom: -v - beta,
left: u - beta, right: -u - beta), beta = offset - cos(phi) * half the page across that side. Each side has a 5-px
rule just outside the kept region and a 15-px bar 10 px further out; the map inside is 20% ink; the chances are the
network's class with noise.

Measured constants below come from the frame model's border model and its measures on the 54 training labels, each
page's rectangle from its held-out logits (`sumrect`), 2026-12-07; remake: `uv run python
scripts/frame_border_measure.py PIPELINE_DIR` on a fitted frame model.
"""
from __future__ import annotations

import math

import numpy as np

SIDES = ("top", "bottom", "left", "right")
CORNERS = (("top", "left"), ("top", "right"), ("bottom", "left"), ("bottom", "right"))
_BASE = np.array([[0.95, 0.04, 0.01], [0.04, 0.95, 0.01], [0.08, 0.02, 0.90]], np.float32)
# Network reading p1 + p2 (held-out, calibrated as `run.chances`) of the printed rules just outside labelled framed
# sides, medians: innermost rule 0.680 (n 177 sides of 48 pages), rules further out 0.859 (n 137). Measured by
# `scripts/frame_rule_readings.py` at commit a4a0db9 (it needed the rule finder, removed since: the readings
# describe the network, not the cut).
RULE_READING = (0.680, 0.859)
# Families (weight, mean px, sd px). POINT_SIDE: border points about a labelled framed side (704,899 points, median
# +1.34 px removed); POINT_BOX, POINT_ARC: points by a labelled box edge or arc (centred); FIT_BOX: the corner piece's
# box edge less the labelled one (12 edges); FIT_ARC: the fitted fillet radius less the labelled arc's face (72).
POINT_SIDE = ((0.1255, -2.3902, 33.6103), (0.2280, -11.2653, 6.8802), (0.5976, 3.1457, 8.1571),
              (0.0489, 153.5000, 158.7395))
POINT_BOX = ((0.1251, -73.5505, 21.5956), (0.8749, 3.2811, 18.2173))
POINT_ARC = ((0.8043, -1.8723, 13.6434), (0.1957, 32.3484, 54.3204))
FIT_BOX = ((1.0, -6.2789, 15.4080),)
FIT_ARC = ((1.0, 31.7644, 189.5608),)
# Label sizes. BOX_DEPTH: the Student-t predictive (df, mean, cov) of a box's two depths as log shares of the long side,
# 6 boxes. PAGE_RADII: (rounded pages, mean log share of the labelled frame's long side, the predictive's scale sd).
# RADIUS_WITHIN: pooled within-page sd of a fillet's log share (72 fillets). Corner and page counts by kind.
BOX_DEPTH = (4.0, (-1.5475, -1.6182), ((0.022037, 0.013656), (0.013656, 0.016637)))
PAGE_RADII = (18, -3.0164, 0.0717)
RADIUS_WITHIN = 0.0448
CORNER_COUNTS = {"square": 138, "box": 6, "fillet": 72}
PAGE_COUNTS = {"rounded": 18, "square": 36}
# Printed-arc coverage (`corners.arc_cover`) at the 72 labelled fillets and 103 labelled square corners: counts with
# none and with the whole arc covered, and the log coverage of the rest (weight, mean, sd).
COVER_COUNTS = {"fillet": 72, "fillet_none": 0, "fillet_full": 38, "square": 103, "square_none": 2, "square_full": 0}
COVER_FILLET = ((0.5325, -2.1547, 1.1713), (0.4675, -0.0350, 0.0194))
COVER_SQUARE = ((0.4597, -5.4884, 0.7445), (0.5403, -3.1600, 1.0700))


def _family(scale, rows):
    from sfzmaps.frame import spreads

    w, mu, sd = zip(*rows)
    return spreads.Family(scale, tuple(v / sum(w) for v in w), mu, sd)


def measured_model():
    """The measured-values table as a `spreads.BorderModel`."""
    from sfzmaps.frame import spreads

    df, mean, cov = BOX_DEPTH
    return spreads.BorderModel(
        point_side=_family("px", POINT_SIDE), point_box=_family("px", POINT_BOX),
        point_arc=_family("px", POINT_ARC), fit_box=_family("px", FIT_BOX), fit_arc=_family("px", FIT_ARC),
        corner_counts=dict(CORNER_COUNTS), box_depth=spreads.Predictive("log share", df, mean, cov),
        radius=spreads.Predictive("log share", PAGE_RADII[0] - 1, (PAGE_RADII[1],), ((PAGE_RADII[2] ** 2,),)),
        fitted_on={"source": "measured table"}, page_counts=dict(PAGE_COUNTS), radius_within=RADIUS_WITHIN,
        cover_fillet=_family("log share", COVER_FILLET), cover_square=_family("log share", COVER_SQUARE),
        cover_counts=dict(COVER_COUNTS))


def make_border_page(h, w, phi, offset, border=None, box=None, arcs=None, rule_reading=None, seed=0):
    """(lum, p, truth) of a framed page.

    offset: side -> px inward of the page edge. border: side -> px the network's outside boundary sits inward of the
    side (negative: outward, over the rules); box and fillet borders move with their sides. Default 0.
    box: dict(corner, du, dv, double=True): a legend box at `corner`, `du` px deep across the left/right side and `dv`
    across the top/bottom side, called outside; a 5-px rule on its map side, a second 10 px further out if `double`;
    15% ink. arcs: dict(radius, rings, gap): a fillet of `radius` at every corner but the box's, cut beyond the
    innermost of `rings` concentric 4-px arcs spaced `gap` px. rule_reading: (inner, outer): p = (1 - r, r, 0) on the
    frame's ink whatever the border (inner on side rules, the box's map-side rule and the innermost arc; outer on the
    rest). truth: `box_inner` (side -> the box edge's px inward of the page edge)."""
    rng = np.random.default_rng(seed)
    border = dict.fromkeys(SIDES, 0.0) | dict(border or {})
    c = math.cos(math.radians(phi))
    half = {"top": h / 2, "bottom": h / 2, "left": w / 2, "right": w / 2}
    beta = {s: offset[s] - c * half[s] for s in SIDES}
    t = math.radians(phi)
    Y, X = np.mgrid[0:h, 0:w]
    dx, dy = X + 0.5 - w / 2.0, Y + 0.5 - h / 2.0
    u, v = math.cos(t) * dx + math.sin(t) * dy, -math.sin(t) * dx + math.cos(t) * dy
    e_of = {"top": v, "bottom": -v, "left": u, "right": -u}

    def dists(shift):
        return {s: e_of[s] - (beta[s] + shift[s]) for s in SIDES}

    def in_box(dist, inset):
        s1, s2 = box["corner"]
        depth = {s1: box["dv"] if s1 in ("top", "bottom") else box["du"],
                 s2: box["dv"] if s2 in ("top", "bottom") else box["du"]}
        return (dist[s1] >= 0) & (dist[s2] >= 0) & (dist[s1] < depth[s1] - inset) & (dist[s2] < depth[s2] - inset)

    def region(dist):
        keep = np.ones((h, w), bool)
        for d in dist.values():
            keep &= d >= 0
        if arcs:
            R = arcs["radius"]
            for s1, s2 in CORNERS:
                if not (box and set(box["corner"]) == {s1, s2}):
                    a, b = dist[s1], dist[s2]
                    keep &= ~((a >= 0) & (b >= 0) & (a < R) & (b < R) & (np.hypot(a - R, b - R) > R))
        if box:
            keep &= ~in_box(dist, 0.0)
        return keep

    dist = dists(dict.fromkeys(SIDES, 0.0))
    K = region(dist)
    ink = np.zeros((h, w), np.float32)
    rule_px, bar_px = np.zeros((h, w), bool), np.zeros((h, w), bool)
    for s in SIDES:
        span = np.ones((h, w), bool)
        for o in SIDES:
            if o != s:
                span &= dist[o] >= -30
        rule_px |= span & (dist[s] < 0) & (dist[s] >= -5)
        bar_px |= span & (dist[s] < -15) & (dist[s] >= -30)
    if arcs:
        R, step = arcs["radius"], 4 + arcs["gap"]
        for s1, s2 in CORNERS:
            if not (box and set(box["corner"]) == {s1, s2}):
                a, b = dist[s1], dist[s2]
                near = (a >= 0) & (b >= 0) & (a < R) & (b < R)
                delta = np.hypot(a - R, b - R)
                for i in range(arcs["rings"]):
                    ring = near & (delta > R + i * step) & (delta <= R + i * step + 4)
                    (rule_px if i == 0 else bar_px)[ring] = True
    box_inner = {}
    if box:
        whole = in_box(dist, 0.0)
        ink[whole & (rng.random((h, w)) < 0.15)] = 1
        rule_px |= whole & ~in_box(dist, 5.0)
        if box.get("double", True):
            bar_px |= whole & in_box(dist, 15.0) & ~in_box(dist, 20.0)
        for s in box["corner"]:
            box_inner[s] = offset[s] + (box["dv"] if s in ("top", "bottom") else box["du"])
    ink[rule_px | bar_px] = 1
    ink[K] = (rng.random((h, w)) < 0.2)[K]
    called = np.where(region(dists(border)), 0, 1).astype(np.uint8)
    p = _BASE[called].transpose(2, 0, 1) * rng.uniform(0.8, 1.2, (3, h, w)).astype(np.float32)
    p /= p.sum(0, keepdims=True)
    if rule_reading:
        for px, r in ((bar_px, rule_reading[1]), (rule_px & ~bar_px, rule_reading[0])):
            p[:, px] = np.array([1 - r, r, 0.0], np.float32)[:, None]
    return (1.0 - ink).astype(np.float32), p.astype(np.float32), dict(box_inner=box_inner)
