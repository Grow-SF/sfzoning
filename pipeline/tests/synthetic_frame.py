"""Synthetic map pages with a known frame, for the shape decision's tests (scaled down so a page fits in about a
second on the cpu).

The truth geometry is written out here independently of `sfzmaps.frame.shape`: the frame is turned by `phi` degrees
about the page centre; with (u, v) the turned coordinates of a pixel's centre, each framed side keeps the pixels whose
inward distance e from its line is >= 0 (top: e = v - beta, bottom: -v - beta, left: u - beta, right: -u - beta).
A side's offset d is its line's inward distance from the page edge's midpoint, so beta = d - cos(phi) * half the page
across that side.  A side given as None has no frame: the map runs to the page's own edge there.

Each framed side has a 5-px rule just outside the kept region and a 15-px bar 10 px further out; the map inside is
20% ink; the chances are the true class with noise.

Measured constants below are rows of "Measured values the tests draw from" in
`docs/superpowers/plans/2026-12-03-frame-from-network-border.md`; the training pages are the frame labels'.
"""
from __future__ import annotations

import math

import numpy as np

from sfzmaps.frame.layout import LONG_PATCHES

SIDES = ("top", "bottom", "left", "right")
CORNERS = (("top", "left"), ("top", "right"), ("bottom", "left"), ("bottom", "right"))
_BASE = np.array([[0.95, 0.04, 0.01], [0.04, 0.95, 0.01], [0.08, 0.02, 0.90]], np.float32)
# Network reading p1 + p2 (held-out, calibrated as `run.chances`) of the printed rules just outside labelled framed
# sides, medians: innermost rule 0.680 (robust sd 0.253, n 177 sides of 48 pages), rules further out 0.859 (robust sd
# 0.180, n 137). `scripts/frame_rule_readings.py`.
RULE_READING = (0.680, 0.859)
# p95 run of a labelled framed side that the network's border does not hold, in network patches (long side /
# `LONG_PATCHES` px): 16 runs on 175 sides of 51 pages, median 1.36, max 10.8. `scripts/frame_border_measure.py`.
WOBBLE_RUN_P95 = 9.4
# Fitted fillet radius (`corners._fit_radius`) less the labelled arc's face, 72 fillets: (weight, mean px, sd px).
# `scripts/frame_border_measure.py`.
FIT_ARC = ((0.9249, 3.21, 37.16), (0.0751, 262.88, 197.97))
# Border points about a labelled framed side, 651,826 points of 51 pages, median +0.76 px removed: (weight, mean px,
# sd px). `point_side` of `scripts/frame_border_measure.py`.
POINT_SIDE = ((0.0585, 99.32, 141.39), (0.1373, -7.86, 31.29), (0.5870, 3.63, 8.52), (0.2171, -11.31, 6.74))


# Label sizes, as `measure.fit_border_model` reads them. BOX_DEPTHS: the three labelled boxes' depths as shares of the
# long side (across the box's top/bottom side, across its left/right side): 1960/1, 1975 p02, 1980-1990-zoning p01
# (an inset 0.079 below the top page edge). PAGE_RADII: (rounded pages, mean log share of the labelled frame's long
# side, the predictive's scale sd sqrt(1 + 1 / n)). RADIUS_WITHIN: pooled within-page sd of a fillet's log share (72
# fillets, 54 degrees of freedom). Both on the 54 training labels, 2026-12-06.
BOX_DEPTHS = ((0.1860, 0.2075), (0.2074, 0.1867), (0.2690, 0.2421))
PAGE_RADII = (18, -3.0164, 0.0717)
RADIUS_WITHIN = 0.0448
# Printed-arc coverage (`corners.arc_cover`, on `PAGE_RADII`) at the 72 labelled fillets and 103 labelled square
# corners: counts with none and with the whole arc covered, and the log coverage of the rest (weight, mean, sd).
# `measure.fit_border_model` on the 54 training labels, 2026-12-06.
COVER_COUNTS = {"fillet": 72, "fillet_none": 0, "fillet_full": 38, "square": 103, "square_none": 2, "square_full": 0}
COVER_FILLET = ((0.5325, -2.1547, 1.1713), (0.4675, -0.0350, 0.0194))
COVER_SQUARE = ((0.4597, -5.4884, 0.7445), (0.5403, -3.1600, 1.0700))
# Side picking, `measure._side_fields` on the 54 training labels' side rows about the network's rectangle (216 sides:
# 187 ruled, 29 on the page edge; 11187 lines short of the opposite side; 2026-12-06). FIT_SIDE: the network's side
# less the matched frame rule's face (px; weight, mean, sd), SIDE_OFF its uniform share; FIT_EDGE, EDGE_OFF: the
# network's side less the paper's edge on page-edge sides. COVER_FRAME: the frame rule's covered columns k of the
# span's n, a beta-binomial mixture (weight, a, b); COVER_NEAR another line's near the network's side, a share
# (beta-binomial, held out -903.5 against -994.2 as a length); COVER_FAR one's far from it, a length (log-normal
# mixture, weight, mean, sd of log px, cut by the span; -74353.6 against -75583.7 as a share). READ_*: logit of a
# line's network reading, outside (at or outward of the labelled side) or inside, inward of the network's side
# (NET_IN) or not (NET_OUT), each beside a uniform over every float64 logit of share READ_OFF. LINE_RATE: other
# lines per px across inward of the labelled side. READING_POWER: the power on the readings' summed log ratio that
# best picks the labelled sides' own candidates (`_reading_power`).
# Counts by held-out likelihood over the 4 page folds.
FIT_SIDE = ((1.0, 1.89484, 9.2404),)
SIDE_OFF = 0.0327603
FIT_EDGE = ((0.838442, -2.27191, 0.159905), (0.161558, -0.963792, 0.34361))
EDGE_OFF = 0.150065
COVER_FRAME = ((0.671704, 1.04472, 0.0992359), (0.328296, 567.326, 1.56188))
COVER_NEAR = ((0.18218, 1.492, 1015.64), (0.518261, 0.521435, 3.06621), (0.29956, 86.5822, 0.67267))
COVER_FAR = ((0.986502, -21.3517, 7.19172), (0.00971941, 6.20125, 0.849417), (0.00377906, 5.37709, 0.10362))
READ_OUTSIDE_NET_IN = ((1.0, 0.041861, 0.786808),)
READ_INSIDE_NET_IN = ((0.380589, -12.4358, 1.771), (0.558075, -8.39451, 2.65367), (0.0613358, -1.06643, 5.22134))
READ_OUTSIDE_NET_OUT = ((0.437345, 1.70986, 0.776394), (0.44441, 9.58955, 3.32081), (0.118245, 14.6203, 1.45319))
READ_INSIDE_NET_OUT = ((1.0, 1.07874, 1.00946),)
READ_OFF = {"read_outside_net_in": 0.0345664, "read_inside_net_in": 4.64887e-05,
            "read_outside_net_out": 0.00145088, "read_inside_net_out": 0.302513}
LINE_RATE = 0.0123069
READING_POWER = 0.281221
# The year's frame shape, `measure._year_fields` on the 54 training labels (2026-12-06): SHEET_ASPECT a sheet's log
# aspect log(W / H) about its year's, centred components (weight, sd), each sheet drawing its own (held-out log
# likelihood 86.30 against 81.18 for one per year), on the 36 aspects of the 10 series with two or more ruled sheets;
# YEAR_ASPECT the Student-t predictive (df, mean, scale) of a year's log aspect from the 19 series' means.
SHEET_ASPECT = ((0.478258, 0.000944384), (0.305114, 0.00972524), (0.216628, 0.0888978))
YEAR_ASPECT = (18.0, -0.157000, 0.0807691)
SIDE_SLOPE = (0.000958, 0.003553)
SIDE_BOW = (1.0042, 3.9052)
PIECE_SLOPE = (-0.5797, -0.7780)
PIECE_BOW = (15.6055, -1.7660)


def point_side_family():
    """`POINT_SIDE` as a `spreads.Family`."""
    from sfzmaps.frame import spreads

    w, mu, sd = zip(*POINT_SIDE)
    return spreads.Family("px", tuple(v / sum(w) for v in w), mu, sd)


def draw(family, n, rng):
    """`n` draws from a `spreads.Family`."""
    k = rng.choice(len(family.weights), size=n, p=np.asarray(family.weights))
    return rng.normal(np.asarray(family.means)[k], np.asarray(family.sds)[k])


def _turn(phi, X, Y, cx, cy):
    t = math.radians(phi)
    dx, dy = X + 0.5 - cx, Y + 0.5 - cy
    return math.cos(t) * dx + math.sin(t) * dy, -math.sin(t) * dx + math.cos(t) * dy


def make_page(h=900, w=1200, phi=1.2, offset=None, blocks=False, seed=0):
    """(lum, p, truth) of a synthetic page.

    offset: side -> px inward of the page edge (None: no frame on that side); default a frame on all four sides.
    blocks: a ruled legend (rectangle) and a badge (circle) inside, called "removed block".
    truth: phi, offset, beta, K (the kept region), cls (0 map, 1 outside, 2 removed block)."""
    rng = np.random.default_rng(seed)
    if offset is None:
        offset = {"top": 80.0, "bottom": 70.0, "left": 90.0, "right": 75.0}
    framed = {s: offset.get(s) is not None for s in SIDES}
    c = math.cos(math.radians(phi))
    half = {"top": h / 2, "bottom": h / 2, "left": w / 2, "right": w / 2}
    beta = {s: offset[s] - c * half[s] for s in SIDES if framed[s]}
    cx, cy = w / 2.0, h / 2.0
    Y, X = np.mgrid[0:h, 0:w]
    u, v = _turn(phi, X, Y, cx, cy)
    inf = np.full((h, w), np.inf)
    dist = {s: inf for s in SIDES}
    if framed["top"]:
        dist["top"] = v - beta["top"]
    if framed["bottom"]:
        dist["bottom"] = -v - beta["bottom"]
    if framed["left"]:
        dist["left"] = u - beta["left"]
    if framed["right"]:
        dist["right"] = -u - beta["right"]
    inside = np.ones((h, w), bool)
    for d in dist.values():
        inside &= d >= 0
    ink = np.zeros((h, w), np.float32)
    for s in SIDES:
        if not framed[s]:
            continue
        span = np.ones((h, w), bool)
        for o in SIDES:
            if o != s:
                span &= dist[o] >= -30
        d = dist[s]
        ink[span & (d < 0) & (d >= -5)] = 1
        ink[span & (d < -15) & (d >= -30)] = 1
    K = inside
    B = np.zeros((h, w), bool)
    if blocks:
        r = (u >= -410) & (u < -260) & (v >= 190) & (v < 300)
        rb = r & ~((u >= -407) & (u < -263) & (v >= 193) & (v < 297))
        ink[rb] = 1
        ink[r & ~rb & (rng.random((h, w)) < 0.25)] = 1
        e_ = np.hypot(u - 340, v + 260)
        circ = e_ <= 30
        ink[circ & (e_ > 26)] = 1
        ink[circ & (e_ <= 26) & (rng.random((h, w)) < 0.25)] = 1
        B = (r | circ) & K
    mapink = K & ~B
    ink[mapink] = (rng.random((h, w)) < 0.2)[mapink]
    cls = np.where(K & ~B, 0, 1).astype(np.uint8)
    cls[B] = 2
    p = _BASE[cls].transpose(2, 0, 1) * rng.uniform(0.8, 1.2, (3, h, w)).astype(np.float32)
    p /= p.sum(0, keepdims=True)
    lum = 1.0 - ink
    truth = dict(phi=phi, offset={s: (offset[s] if framed[s] else 0.0) for s in SIDES}, beta=beta, K=K, cls=cls)
    return lum.astype(np.float32), p.astype(np.float32), truth


def measured_model():
    """The measured-values table as a `spreads.BorderModel`.

    Fitted box edge: N(1.9, 9.5) px (174 rule sides of 51 pages); fitted arc: `FIT_ARC`; 30 of 204 sides on
    the page edge; corners 129 square, 3 box, 72 fillet; pages 18 rounded, 33 square; sizes `BOX_DEPTHS`,
    `PAGE_RADII`, `RADIUS_WITHIN`; arc coverage `COVER_FILLET`, `COVER_SQUARE`; side picking `FIT_SIDE`,
    `SIDE_OFF`, `FIT_EDGE`, `EDGE_OFF`, `COVER_*`, `READ_*`, `READ_OFF`, `LINE_RATE`, `READING_POWER`, `SIDE_*`,
    `PIECE_*` (no year: see `year_model`). Point families (side, box, arc): N(0, 9.5) px, since the +1.9 px offset
    belongs to the fitted families only (in both, the EM would remove it and the snap expect it)."""
    from sfzmaps.frame import spreads

    side = gaussian("px", 1.9, 9.5)
    point = gaussian("px", 0.0, 9.5)
    w, mu, sd = zip(*FIT_ARC)
    fit_arc = spreads.Family("px", tuple(v / sum(w) for v in w), mu, sd)
    return spreads.BorderModel(
        point_side=point, point_box=point, point_arc=point, fit_side=_family("px", FIT_SIDE), fit_box=side,
        fit_arc=fit_arc, side_off=SIDE_OFF,
        edge_share=30 / 204,
        corner_counts={"square": 129, "box": 3, "fillet": 72},
        box_depth=spreads.Predictive.of(np.log(BOX_DEPTHS), "log share"),
        radius=spreads.Predictive("log share", PAGE_RADII[0] - 1, (PAGE_RADII[1],), ((PAGE_RADII[2] ** 2,),)),
        fitted_on={"source": "plan table", "pages": 51, "sides": 174},
        page_counts={"rounded": 18, "square": 33}, radius_within=RADIUS_WITHIN,
        cover_fillet=_family("log share", COVER_FILLET), cover_square=_family("log share", COVER_SQUARE),
        cover_counts=dict(COVER_COUNTS), cover_frame=_beta_mix(COVER_FRAME), cover_near=_beta_mix(COVER_NEAR),
        cover_far=_length_mix(COVER_FAR), side_slope=SIDE_SLOPE, side_bow=SIDE_BOW, piece_slope=PIECE_SLOPE,
        piece_bow=PIECE_BOW, fit_edge=_family("px", FIT_EDGE), edge_off=EDGE_OFF,
        read_outside_net_in=_family("logit", READ_OUTSIDE_NET_IN),
        read_inside_net_in=_family("logit", READ_INSIDE_NET_IN),
        read_outside_net_out=_family("logit", READ_OUTSIDE_NET_OUT),
        read_inside_net_out=_family("logit", READ_INSIDE_NET_OUT), line_rate=LINE_RATE,
        read_off=dict(READ_OFF), reading_power=READING_POWER)


def gaussian(scale, mean, sd):
    """A one-Gaussian `spreads.Family` on `scale`."""
    from sfzmaps.frame import spreads

    return spreads.Family(scale, (1.0,), (float(mean),), (float(sd),))


def _family(scale, rows):
    from sfzmaps.frame import spreads

    w, mu, sd = zip(*rows)
    return spreads.Family(scale, tuple(v / sum(w) for v in w), mu, sd)


def year_model(sharing="sheet"):
    """`measured_model` with the year's measured shape: `SHEET_ASPECT`, `YEAR_ASPECT`, under `sharing`."""
    import dataclasses

    from sfzmaps.frame import spreads

    w, sd = zip(*SHEET_ASPECT)
    df, mu, sc = YEAR_ASPECT
    return dataclasses.replace(
        measured_model(), sheet_aspect=spreads.Family("log ratio", tuple(v / sum(w) for v in w), (0.0,) * len(w), sd),
        year_aspect=spreads.Predictive("log ratio", df, (mu,), ((sc ** 2,),)), year_sharing=sharing)


def _length_mix(rows):
    from sfzmaps.frame import spreads

    w, mu, sd = zip(*rows)
    return spreads.LengthMix(tuple(v / sum(w) for v in w), mu, sd)


def _beta_mix(rows):
    from sfzmaps.frame import spreads

    w, a, b = zip(*rows)
    return spreads.BetaMix(tuple(v / sum(w) for v in w), a, b)


def make_border_page(h, w, phi, offset, border=None, wobble=None, inner_line=None, unruled=(), box=None, arcs=None,
                     stray=None, bow_top=0.0, blocks=False, rule_reading=None, seed=0):
    """(lum, p, truth) of a page drawn as `make_page`, plus the network's border and the printed features the frame
    decision must handle.

    offset: side -> px inward of the page edge (None: no frame).
    border: side -> px the network's outside boundary sits inward of the side (negative: outward, over the rules);
        box and fillet borders move with their sides. Default 0.
    wobble: (side, depth_px[, length_px]): a blank strip just inside the side, called outside, centred on its middle,
        `length_px` long (default `WOBBLE_RUN_P95` patches), depth sinusoidal from 0 at its ends to `depth_px`.
    inner_line: dict(share_from_edge, length_share, start_share, thick, reading[, side="top"]): a line inside the map
        parallel to `side`, `share_from_edge` of the page in from its edge, `length_share` of the frame's span long
        from `start_share` of it, `thick` px; its px read p = (1 - reading, reading, 0).
    unruled: framed sides with no printed rule or bar.
    box: dict(corner, du, dv, double=True, below=0): a legend box at `corner`, `du` px deep across the left/right side
        and `dv` across the top/bottom side, called outside; a 5-px rule on its map side, a second 10 px further out
        if `double`; 15% ink. `below`: an inset that many px in from the top/bottom side, blank paper between (called
        outside) and a 5-px rule on the inset's edge facing it.
    arcs: dict(radius, rings, gap): a fillet of `radius` at every framed corner but the box's, cut beyond the
        innermost of `rings` concentric 4-px arcs spaced `gap` px.
    stray: dict(corner, radius): an inkless disc about the frame corner, called outside.
    bow_top: the top side's inward bow (px) at its middle, a parabola zero at the left and right sides.
    blocks: as in `make_page`.
    rule_reading: (inner, outer): p = (1 - r, r, 0) on the frame's ink whatever the border: inner on side rules, the
        box's map-side rule and the innermost arc; outer on bars, other box rules and outer arcs. None: ink reads as
        its region. The box and arc rules reuse `RULE_READING` (unmeasured for them).
    `called` takes every overridden px's class at even odds.
    truth: make_page's keys (phi, offset, beta, K, cls), `bow_top`, `arc` (fillet radius, 0 if none), `called` (the
        network's class per px: 0 map, 1 outside, 2 removed block), masks `inner_line`, `wobble_strip` and `map_ink`
        (ink of the kept map), `box_inner` (side -> box edge's px inward of the page edge)."""
    rng = np.random.default_rng(seed)
    framed = {s: offset.get(s) is not None for s in SIDES}
    border = dict.fromkeys(SIDES, 0.0) | dict(border or {})
    unruled = set(unruled)
    c = math.cos(math.radians(phi))
    half = {"top": h / 2, "bottom": h / 2, "left": w / 2, "right": w / 2}
    beta = {s: offset[s] - c * half[s] for s in SIDES if framed[s]}
    cx, cy = w / 2.0, h / 2.0
    Y, X = np.mgrid[0:h, 0:w]
    u, v = _turn(phi, X, Y, cx, cy)
    e_of = {"top": v, "bottom": -v, "left": u, "right": -u}
    al_of = {"top": u, "bottom": u, "left": v, "right": v}
    inf = np.full((h, w), np.inf)

    def span_of(side):
        """(lo, hi) of the frame along `side` (the page's own half extent where a neighbour has no frame)."""
        if side in ("top", "bottom"):
            return beta.get("left", -cx), -beta.get("right", -cx)
        return beta.get("top", -cy), -beta.get("bottom", -cy)

    def dists(shift):
        """Per side the inward distance from the side's line moved `shift[side]` px inward (inf: no frame)."""
        d = {s: inf for s in SIDES}
        for s in SIDES:
            if not framed[s]:
                continue
            b = beta[s] + shift[s]
            if s == "top" and bow_top:
                lo, hi = beta["left"] + shift["left"], -(beta["right"] + shift["right"])
                m, hw = (lo + hi) / 2, (hi - lo) / 2
                b = b + bow_top * (1 - ((u - m) / hw) ** 2)
            d[s] = e_of[s] - b
        return d

    def box_depth(s):
        """The box's depth across side `s` of its corner, from that side (blank paper `below` it included)."""
        return box["dv"] + box.get("below", 0.0) if s in ("top", "bottom") else box["du"]

    def in_box(dist, inset):
        """Px of the corner box less a band `inset` px wide along its map-side edges."""
        s1, s2 = box["corner"]
        depth = {s: box_depth(s) for s in (s1, s2)}
        da = {s: dist[s] if framed[s] else e_of[s] + c * half[s] for s in (s1, s2)}
        return (da[s1] >= 0) & (da[s2] >= 0) & (da[s1] < depth[s1] - inset) & (da[s2] < depth[s2] - inset)

    def region(dist):
        """The kept region of the frame drawn by `dist`: inside every side, less the fillets' corners and the box."""
        keep = np.ones((h, w), bool)
        for d in dist.values():
            keep &= d >= 0
        if arcs:
            R = arcs["radius"]
            for s1, s2 in CORNERS:
                if framed[s1] and framed[s2] and not (box and set(box["corner"]) == {s1, s2}):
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
        if not framed[s] or s in unruled:
            continue
        span = np.ones((h, w), bool)
        for o in SIDES:
            if o != s:
                span &= dist[o] >= -30
        d = dist[s]
        rule_px |= span & (d < 0) & (d >= -5)
        bar_px |= span & (d < -15) & (d >= -30)
    ink[rule_px | bar_px] = 1
    if arcs:
        R, step = arcs["radius"], 4 + arcs["gap"]
        for s1, s2 in CORNERS:
            if framed[s1] and framed[s2] and not (box and set(box["corner"]) == {s1, s2}):
                a, b = dist[s1], dist[s2]
                near = (a >= 0) & (b >= 0) & (a < R) & (b < R)
                delta = np.hypot(a - R, b - R)
                for i in range(arcs["rings"]):
                    ring = near & (delta > R + i * step) & (delta <= R + i * step + 4)
                    ink[ring] = 1
                    (rule_px if i == 0 else bar_px)[ring] = True
    box_inner = {}
    if box:
        whole = in_box(dist, 0.0)
        s1 = box["corner"][0]
        da1 = dist[s1] if framed[s1] else e_of[s1] + c * half[s1]
        below = box.get("below", 0.0)
        inset = whole & (da1 >= below)  # the box less the blank paper between it and its top/bottom side
        ink[inset & (rng.random((h, w)) < 0.15)] = 1
        rule_px |= inset & ~in_box(dist, 5.0)
        if below:
            bar_px |= inset & (da1 < below + 5) & in_box(dist, 5.0)
        if box.get("double", True):
            bar_px |= inset & in_box(dist, 15.0) & ~in_box(dist, 20.0)
        ink[rule_px | bar_px] = 1
        for s in box["corner"]:
            box_inner[s] = (offset[s] if framed[s] else 0.0) + box_depth(s)
    B = np.zeros((h, w), bool)
    if blocks:
        r = (u >= -410) & (u < -260) & (v >= 190) & (v < 300)
        rb = r & ~((u >= -407) & (u < -263) & (v >= 193) & (v < 297))
        ink[rb] = 1
        ink[r & ~rb & (rng.random((h, w)) < 0.25)] = 1
        e_ = np.hypot(u - 340, v + 260)
        circ = e_ <= 30
        ink[circ & (e_ > 26)] = 1
        ink[circ & (e_ <= 26) & (rng.random((h, w)) < 0.25)] = 1
        B = (r | circ) & K
    wobble_strip = np.zeros((h, w), bool)
    if wobble:
        s, depth = wobble[:2]
        length = wobble[2] if len(wobble) > 2 else WOBBLE_RUN_P95 * max(h, w) / LONG_PATCHES
        lo, hi = span_of(s)
        a0 = (lo + hi - length) / 2.0
        t = (al_of[s] - a0) / length
        wobble_strip = K & (t >= 0) & (t <= 1) & (dist[s] < depth * (1 - np.cos(2 * np.pi * t)) / 2)
    stray_disc = np.zeros((h, w), bool)
    if stray:
        s1, s2 = stray["corner"]
        a = dist[s1] if framed[s1] else e_of[s1] + c * half[s1]
        b = dist[s2] if framed[s2] else e_of[s2] + c * half[s2]
        stray_disc = K & (np.hypot(a, b) < stray["radius"])
    line = np.zeros((h, w), bool)
    if inner_line:
        s = inner_line.get("side", "top")
        lo, hi = span_of(s)
        e0 = inner_line["share_from_edge"] * (h if s in ("top", "bottom") else w) - c * half[s]
        a0 = lo + inner_line["start_share"] * (hi - lo)
        a1 = a0 + inner_line["length_share"] * (hi - lo)
        line = K & (e_of[s] >= e0) & (e_of[s] < e0 + inner_line["thick"]) & (al_of[s] >= a0) & (al_of[s] < a1)
    mapink = K & ~B & ~wobble_strip & ~stray_disc
    ink[mapink] = (rng.random((h, w)) < 0.2)[mapink]
    ink[line] = 1
    cls = np.where(K & ~B, 0, 1).astype(np.uint8)
    cls[B] = 2
    called = np.where(region(dists(border)), 0, 1).astype(np.uint8)
    called[B] = 2
    called[wobble_strip | stray_disc] = 1
    p = _BASE[called].transpose(2, 0, 1) * rng.uniform(0.8, 1.2, (3, h, w)).astype(np.float32)
    p /= p.sum(0, keepdims=True)
    if inner_line:
        q = np.array([1 - inner_line["reading"], inner_line["reading"], 0.0], np.float32)
        p[:, line] = q[:, None]
        called[line] = 0 if q[0] >= q[1] + q[2] else 1  # the network's class at even odds, as `border.network_kept`
    if rule_reading:
        for px, r in ((bar_px, rule_reading[1]), (rule_px & ~bar_px, rule_reading[0])):
            q = np.array([1 - r, r, 0.0], np.float32)
            p[:, px] = q[:, None]
            called[px] = 0 if q[0] >= q[1] + q[2] else 1
    lum = 1.0 - ink
    truth = dict(phi=phi, offset={s: (offset[s] if framed[s] else 0.0) for s in SIDES}, beta=beta,
                 bow_top=bow_top, arc=(arcs["radius"] if arcs else 0.0), K=K, cls=cls, called=called,
                 inner_line=line, wobble_strip=wobble_strip, box_inner=box_inner,
                 map_ink=K & ~B & (ink > 0) & ~line)
    return lum.astype(np.float32), p.astype(np.float32), truth


LABEL_SCATTER = 1.1  # px sd of a hand-placed label vertex about its line, typed: about a pixel
ARC_STEP = 30.0  # px between label vertices along a corner arc (`inputs/frame-labels/README.md`: "every ~30 px")
BOW_STEP = 350.0  # px between label vertices along a bowed side (README: "every 300-400 px")


def synthetic_label(w, h, phi, offsets, top_left=None, top_right=None, bottom_left=None, bottom_right=None, r=0.0,
                    bow_points=0.0, scatter=0.0, grid=1.0, seed=0, **page_edges):
    """Label outline vertices, page (x, y), of the frame `make_border_page` draws on a `w` x `h` page, written by the
    rules of `inputs/frame-labels/README.md`.

    offsets: as `make_border_page`; None, or `<side>_page_edge=True`, puts that side on the page edge (x = 0 or w,
        y = 0 or h).
    top_left .. bottom_right: None (square), "fillet" (radius `r` tangent to both sides, a vertex every `ARC_STEP`
        px) or ("box", du, dv) as `make_border_page`'s `box` (three vertices).
    bow_points: inward parabolic bow (px) at the middle of every framed side, a vertex every `BOW_STEP` px.
    scatter: sd (px) of normal noise on each vertex's x and y; page-edge coordinates stay exact.
    grid: px grid the coordinates are rounded to (training labels: 1, or 0.1 for 1921-1935 and some 1980-1996);
        0 leaves them unrounded."""
    rng = np.random.default_rng(seed)
    kinds = {("top", "left"): top_left, ("top", "right"): top_right, ("bottom", "left"): bottom_left,
             ("bottom", "right"): bottom_right}
    edge = {s: offsets.get(s) is None or bool(page_edges.get(f"{s}_page_edge", False)) for s in SIDES}
    t = math.radians(phi)
    c, sn = math.cos(t), math.sin(t)
    cx, cy = w / 2.0, h / 2.0
    half = {"top": h / 2, "bottom": h / 2, "left": w / 2, "right": w / 2}
    # e_s(x, y) = gx x + gy y + g0 at the label's px coordinates (px centres at +0.5, as `_turn`)
    gu = (c, sn, c * (0.5 - cx) + sn * (0.5 - cy))
    gv = (-sn, c, -sn * (0.5 - cx) + c * (0.5 - cy))
    grad = {"top": gv, "bottom": tuple(-q for q in gv), "left": gu, "right": tuple(-q for q in gu)}
    border_line = {"top": (0.0, 1.0, 0.0), "bottom": (0.0, 1.0, float(h)), "left": (1.0, 0.0, 0.0),
                   "right": (1.0, 0.0, float(w))}

    def e_line(s, target):
        """The line e_s = target as (a, b, k): a x + b y = k."""
        gx, gy, g0 = grad[s]
        return gx, gy, target - g0

    # side lines: e = beta when framed, else the page edge; box depths on a page-edge side count from e = -cos(phi) half
    base = {s: (-c * half[s] if edge[s] else offsets[s] - c * half[s]) for s in SIDES}
    side_line = {s: (border_line[s] if edge[s] else e_line(s, base[s])) for s in SIDES}

    def meet(l1, l2):
        (a1, b1, k1), (a2, b2, k2) = l1, l2
        x, y = np.linalg.solve(np.array([[a1, b1], [a2, b2]]), np.array([k1, k2]))
        return float(x), float(y)

    def on_edge(*sides):
        return {("x" if s in ("left", "right") else "y") for s in sides if edge[s]}

    def corner_points(corner):
        """The corner's vertices from its top/bottom side s1 to its left/right side s2, each with the page-edge
        coordinates it lies on."""
        s1, s2 = corner
        kind = kinds[corner]
        if kind is None or kind == "square":
            return [(meet(side_line[s1], side_line[s2]), on_edge(s1, s2))]
        if kind == "fillet":
            n = max(1, math.ceil(r * math.pi / 2 / ARC_STEP))
            ths = np.linspace(0.0, math.pi / 2, n + 1)  # 0 on s1, pi/2 on s2
            return [(meet(e_line(s1, base[s1] + r * (1 - math.cos(th))), e_line(s2, base[s2] + r * (1 - math.sin(th)))),
                     set()) for th in ths]
        _, du, dv = kind
        e1, e2 = base[s1] + dv, base[s2] + du
        return [(meet(side_line[s1], e_line(s2, e2)), on_edge(s1)), (meet(e_line(s1, e1), e_line(s2, e2)), set()),
                (meet(e_line(s1, e1), side_line[s2]), on_edge(s2))]

    # clockwise: each corner, then the side after it
    walk = [(("top", "left"), True, "top"), (("top", "right"), False, "right"),
            (("bottom", "right"), True, "bottom"), (("bottom", "left"), False, "left")]
    lists = [corner_points(cn)[::-1] if rev else corner_points(cn) for cn, rev, _ in walk]
    out = []
    for i, (_, _, side) in enumerate(walk):
        out.extend(lists[i])
        if bow_points and not edge[side]:
            p0, p1 = np.array(lists[i][-1][0]), np.array(lists[(i + 1) % 4][0][0])
            n = max(1, round(float(np.hypot(*(p1 - p0))) / BOW_STEP))
            inward = np.array(grad[side][:2])
            for lam in np.arange(1, n) / n:
                q = p0 + lam * (p1 - p0) + 4 * bow_points * lam * (1 - lam) * inward
                out.append(((float(q[0]), float(q[1])), set()))
    poly = []
    for (x, y), fixed in out:
        dx, dy = rng.normal(0.0, scatter, 2) if scatter else (0.0, 0.0)
        x, y = (x if "x" in fixed else x + float(dx)), (y if "y" in fixed else y + float(dy))
        poly.append((round(x / grid) * grid, round(y / grid) * grid) if grid else (x, y))
    return poly
