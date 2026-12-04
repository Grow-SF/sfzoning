"""Synthetic map pages with a known frame, for the shape decision's tests (ported from the issue #71 spike's
`make_synth`, scaled down so a page fits in about a second on the cpu).

The truth geometry is written out here independently of `sfzmaps.frame.shape`: the frame is turned by `phi` degrees
about the page centre; with (u, v) the turned coordinates of a pixel's centre, each framed side keeps the pixels whose
inward distance e from its line is >= 0 (top: e = v - beta, bottom: -v - beta, left: u - beta, right: -u - beta).
A side's offset d is its line's inward distance from the page edge's midpoint, so beta = d - cos(phi) * half the page
across that side.  A side given as None has no frame: the map runs to the page's own edge there.

Each framed side has a 5-px rule just outside the kept region and a 15-px bar 10 px further out; the map inside is
20% ink; the chances are the true class with noise.
"""
from __future__ import annotations

import math

import numpy as np

from sfzmaps.frame.layout import LONG_PATCHES

SIDES = ("top", "bottom", "left", "right")
CORNERS = (("top", "left"), ("top", "right"), ("bottom", "left"), ("bottom", "right"))
_BASE = np.array([[0.95, 0.04, 0.01], [0.04, 0.95, 0.01], [0.08, 0.02, 0.90]], np.float32)
# The network's ink-weighted reading (p1 + p2, held-out chances calibrated as `run.chances`, no long-line curve) of the
# printed rules just outside the labelled framed sides of the training pages: the plan's "Measured values" row
# "network reading of the printed rules just outside the labelled sides", measured by
# `scripts/frame_rule_readings.py`. The innermost rule median 0.680 (robust sd 0.253, p5 0.154, p25 0.448, p95
# 0.933; n 177 sides of 48 pages, 27% at or below even odds), the rules further out median 0.859 (robust sd 0.180;
# n 137); the innermost rule sits a median 2 px (max 8) outside the labelled edge.
RULE_READING = (0.680, 0.859)  # (innermost rule, rules further out): the medians
RULE_READING_INNER_P25 = 0.448  # the innermost rule's p25: a rule read as map at even odds
# The runs of a labelled framed side the network's held-out border does not hold (no border point the page's fitted
# rectangle puts on the side; runs reaching the side's ends left out): the plan's "Measured values" row "runs of a
# framed side the border does not hold", measured by `scripts/frame_border_measure.py`. 16 runs on 175 framed sides
# of 51 training pages: median 1.36 network patches (74.5 px), p95 9.4 patches (408 px), max 10.8.
WOBBLE_RUN_P95 = 9.4  # network patches (the page's long side / `layout.LONG_PATCHES` each)
# The radius the decision fits to a fillet piece's border points (`corners._fit_radius`) less the labelled arc's face,
# both about the fitted rectangle, on the 72 labelled fillets of the 51 training pages: two Gaussians (weight, mean px,
# sd px), the count by held-out likelihood with a collapsing fold scored by its best smaller fit (the plan's
# "Measured values" row "fitted arc about the labelled arc", `scripts/frame_border_measure.py`, fix round 2).
FIT_ARC = ((0.9249, 3.21, 37.16), (0.0751, 262.88, 197.97))
# The border points about a labelled framed side, as measured (`point_side` of `scripts/frame_border_measure.py`,
# Task 5 fix round 1: 651,826 points of the framed sides of 51 training pages, the median +0.76 px taken off): four
# Gaussians (weight, mean px, sd px), the heavy tails included.
POINT_SIDE = ((0.0585, 99.32, 141.39), (0.1373, -7.86, 31.29), (0.5870, 3.63, 8.52), (0.2171, -11.31, 6.74))


# The sizes of the training labels (`measure.fit_border_model`, Task 5 fix round 2): the three labelled legend boxes'
# depths as shares of the page's long side (across the box's top/bottom side, across its left/right side: 1960/1,
# 1975 p02, 1980-1990-zoning p01), and the 18 rounded pages' radii: (pages, the mean of their log shares, the
# predictive's scale sd sqrt(1 + 1 / n)), a fillet's log share about its page's mean: the pooled within-page sd
# (72 fillets, 54 degrees of freedom).
BOX_DEPTHS = ((0.1860, 0.2075), (0.2074, 0.1867), (0.2690, 0.2421))
PAGE_RADII = (18, -3.1855, 0.1914)
RADIUS_WITHIN = 0.0448
# The printed-arc coverage (`corners.arc_cover`) at the 72 labelled fillets and the 94 labelled square corners between
# two framed sides of the training pages (`measure.fit_border_model`, Task 5 fix round 2): corners with no arc stroke,
# with the whole quarter arc covered, and the log coverage of the rest (weight, mean, sd).
COVER_COUNTS = {"fillet": 72, "fillet_none": 0, "fillet_full": 50, "square": 94, "square_none": 2, "square_full": 0}
COVER_FILLET = ((0.4709, -1.8127, 1.3098), (0.5291, -0.0417, 0.0301))
COVER_SQUARE = ((1.0, -4.1099, 1.5054),)


def point_side_family():
    """`POINT_SIDE` as a `spreads.Family`."""
    from sfzmaps.frame import spreads

    w, mu, sd = zip(*POINT_SIDE)
    return spreads.Family("px", tuple(v / sum(w) for v in w), mu, sd)


def draw(family, n, rng):
    """`n` values drawn from a `spreads.Family` (a component per value by its weight, then its Gaussian)."""
    k = rng.choice(len(family.weights), size=n, p=np.asarray(family.weights))
    return rng.normal(np.asarray(family.means)[k], np.asarray(family.sds)[k])


def _turn(phi, X, Y, cx, cy):
    t = math.radians(phi)
    dx, dy = X + 0.5 - cx, Y + 0.5 - cy
    return math.cos(t) * dx + math.sin(t) * dy, -math.sin(t) * dx + math.cos(t) * dy


def make_page(h=900, w=1200, phi=1.2, offset=None, bow_top=0.0, arc=0.0, notch=None, blocks=False,
              blank_strip=0, gap=0, seed=0):
    """(lum, p, truth) of a synthetic page.

    offset: side -> px inward of the page edge (None: no frame on that side); default a frame on all four sides.
    bow_top: the top side's inward bow at its middle (a parabola, zero where it meets the left and right sides).
    arc: the fillet radius at every corner between two framed sides (tangent to both).
    notch: dict(side="bottom", psi, a0, a1, d): a ruled box cut from the kept region at angle psi, along in [a0, a1)
        and inward distance e < d in the psi-turned frame (the spike's form); `ruled=False` leaves out the rule
        along its three inner sides; `ink` is the share of the box's inside that is ink (default 0.15).
    blocks: a ruled legend (rectangle) and a badge (circle) inside, called "removed block".
    blank_strip: a strip this wide just inside the left side with no ink, which the chances call "outside".
    gap: blank paper this wide (called map) just inside every framed side, between the rule and the map's ink.
    truth: phi, offset, beta, bow_top, arc, K (the kept region), cls (0 map, 1 outside, 2 removed block)."""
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
        bow = 0.0
        if bow_top:
            lo, hi = beta["left"], -beta["right"]
            m, hw = (lo + hi) / 2, (hi - lo) / 2
            bow = bow_top * (1 - ((u - m) / hw) ** 2)
        dist["top"] = v - (beta["top"] + bow)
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
    cut_arc = np.zeros((h, w), bool)
    if arc > 0:
        for s1, s2 in CORNERS:
            if not (framed[s1] and framed[s2]):
                continue
            a, b = dist[s1], dist[s2]
            near = (a >= 0) & (b >= 0) & (a < arc) & (b < arc)
            delta = np.hypot(a - arc, b - arc)
            cut_arc |= near & (delta > arc)
            ink[near & (delta > arc) & (delta < arc + 4)] = 1
    K = inside & ~cut_arc
    if notch:
        un, vn = _turn(notch["psi"], X, Y, cx, cy)
        e, al = {"top": (vn, un), "bottom": (-vn, un), "left": (un, vn), "right": (-un, vn)}[notch["side"]]
        N = (al >= notch["a0"]) & (al < notch["a1"]) & (e < notch["d"]) & K
        strip = N & ((e >= notch["d"] - 4) | (al < notch["a0"] + 4) | (al >= notch["a1"] - 4))
        if not notch.get("ruled", True):  # no rule: the strip gets the box's own 15% ink
            strip = np.zeros((h, w), bool)
        ink[strip] = 1
        ink[N & ~strip & (rng.random((h, w)) < notch.get("ink", 0.15))] = 1
        K &= ~N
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
    strip = np.zeros((h, w), bool)
    if blank_strip:
        strip = K & (dist["left"] < blank_strip)
    if gap:
        for s in SIDES:
            if framed[s]:
                strip |= K & (dist[s] < gap)
    mapink = K & ~B & ~strip
    ink[mapink] = (rng.random((h, w)) < 0.2)[mapink]
    cls = np.where(K & ~B, 0, 1).astype(np.uint8)
    cls[B] = 2
    called = cls.copy()
    if blank_strip:
        called[K & (dist["left"] < blank_strip)] = 1
    p = _BASE[called].transpose(2, 0, 1) * rng.uniform(0.8, 1.2, (3, h, w)).astype(np.float32)
    p /= p.sum(0, keepdims=True)
    lum = 1.0 - ink
    truth = dict(phi=phi, offset={s: (offset[s] if framed[s] else 0.0) for s in SIDES}, beta=beta,
                 bow_top=bow_top, arc=arc, K=K, cls=cls)
    return lum.astype(np.float32), p.astype(np.float32), truth


def measured_model():
    """The plan's "Measured values the tests draw from" table as a `spreads.BorderModel`: the side row (median +1.9 px
    inward, robust sd 9.5 px, 174 rule sides of 51 training pages) for the fitted side and box edge, the measured
    `FIT_ARC` for the fitted arc; 30 of 204 sides the page edge; corners 129 square, 3 box,
    72 fillet; pages 18 rounded, 33 square; the sizes as `measure.fit_border_model` reads them from the training
    labels (Task 5 fix round 2): `BOX_DEPTHS`, the three training boxes' two depths, jointly (`spreads.Predictive`),
    `PAGE_RADII` the 18 rounded pages' radii (each the mean of its four fillets' log shares, `spreads.Predictive`)
    and `RADIUS_WITHIN` a fillet's log share about its page's; the printed-arc coverage `COVER_*`.

    The point families (border points about a side, box edge or arc) take the row's sd about mean 0: the +1.9 px is
    where the border's fitted side sits about the labelled side, so it belongs to the fitted families only; with it in
    the point families too, the rectangle EM takes it off the border once and the snap expects it again (no per-point
    spread is in this table: the measured ones, `scripts/frame_border_measure.py`, are mixtures with heavy tails and
    the box families rest on three boxes, see the plan's rows)."""
    from sfzmaps.frame import spreads

    side = spreads.Family.gaussian("px", 1.9, 9.5)
    point = spreads.Family.gaussian("px", 0.0, 9.5)
    w, mu, sd = zip(*FIT_ARC)
    fit_arc = spreads.Family("px", tuple(v / sum(w) for v in w), mu, sd)
    return spreads.BorderModel(
        point_side=point, point_box=point, point_arc=point, fit_side=side, fit_box=side, fit_arc=fit_arc,
        edge_share=30 / 204,
        corner_counts={"square": 129, "box": 3, "fillet": 72},
        box_depth=spreads.Predictive.of(np.log(BOX_DEPTHS), "log share"),
        radius=spreads.Predictive("log share", PAGE_RADII[0] - 1, (PAGE_RADII[1],), ((PAGE_RADII[2] ** 2,),)),
        fitted_on={"source": "plan table", "pages": 51, "sides": 174},
        page_counts={"rounded": 18, "square": 33}, radius_within=RADIUS_WITHIN,
        cover_fillet=_family("log share", COVER_FILLET), cover_square=_family("log share", COVER_SQUARE),
        cover_counts=dict(COVER_COUNTS))


def _family(scale, rows):
    from sfzmaps.frame import spreads

    w, mu, sd = zip(*rows)
    return spreads.Family(scale, tuple(v / sum(w) for v in w), mu, sd)


def make_border_page(h, w, phi, offset, border=None, wobble=None, inner_line=None, unruled=(), box=None, arcs=None,
                     stray=None, bow_top=0.0, blocks=False, rule_reading=None, seed=0):
    """(lum, p, truth) of a synthetic page as `make_page` draws it (frame turned by `phi`, a 5-px rule just outside
    each framed side and a 15-px bar 10 px further out, the map 20% ink), with the network's own border placed and
    the printed features the frame decision must handle.

    offset: side -> px inward of the page edge (None: no frame, the map runs to the page's edge).
    border: side -> px the network's "outside" boundary sits inward of the side (negative: outward, over the rules);
        a corner box's or fillet's border moves with its sides.  Default 0 on every side.
    wobble: (side, depth_px[, length_px]): just inside that side a blank strip (no map ink) that the network calls
        outside, centred on the side's middle, `length_px` long (default the measured p95 run of a side the border
        does not hold, `WOBBLE_RUN_P95` network patches), its depth running sinusoidally from 0 at its ends to
        `depth_px` at its middle.
    inner_line: dict(share_from_edge, length_share, start_share, thick, reading[, side="top"]): a printed line inside
        the map, parallel to `side`, `share_from_edge` of the page across that side in from the page's edge,
        `length_share` of the frame's span long, starting `start_share` of the span from its low end, `thick` px;
        its px read `reading` (p = (1 - reading, reading, 0)), and `called` is that reading's class at even odds.
    unruled: sides that keep their frame geometry but have no printed rule or bar.
    box: dict(corner, du, dv, double=True, below=0): a legend box cut from the map at `corner`, `du` px deep across
        the corner's left/right side and `dv` px across its top/bottom side; a 5-px rule on its map side and, if
        `double`, a second one 10 px further toward the corner; 15% ink inside.  Called outside.  `below`: the box
        (an inset) stands that many px in from the corner's top/bottom side, with blank paper between (no ink,
        called outside with the box: the cut reaches the side) and a 5-px rule along the inset's edge facing it.
    arcs: dict(radius, rings, gap): a fillet of `radius` at every corner between two framed sides but the box's (the
        cut beyond the innermost arc), with `rings` concentric 4-px arcs, each `gap` px further toward the corner.
    stray: dict(corner, radius): a disc of that radius about the frame's corner that the network calls outside and
        that holds no ink (the map's blank corner).
    bow_top, blocks: as in `make_page`.
    rule_reading: (inner, outer): the network's reading of the frame's own ink whatever the border, p = (1 - r, r, 0)
        on every framed side's rule px, the box's map-side rule and the innermost arc (inner), and on the bars, the
        box's other rules and the outer arcs (outer); `called` its class at even odds; None: the frame's ink reads as
        the region it lies in.  Measured on the training pages beside framed sides (`RULE_READING`); the box's and
        the arcs' rules take the same readings, as no reading of them is measured.
    truth: make_page's keys (phi, offset, beta, bow_top, arc, K, cls) and `called` (the network's class per px:
        0 map, 1 outside, 2 removed block), `inner_line` (mask), `wobble_strip` (mask), `box_inner` (side -> the
        box edge's offset px inward of the page edge), `map_ink` (mask: map ink of the kept map)."""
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


# How far a hand-placed label vertex sits from the line it was put on: frame-facts 4b, "the labelled edge scatters
# about its fit by a robust sd of p50 1.1 px" (the training labels).
LABEL_SCATTER = 1.1
ARC_STEP = 30.0  # px between label vertices along a corner arc: label rule 2 ("points every ~30 px along it")
BOW_STEP = 350.0  # px between label vertices along a bowed side: label rule 8 ("every 300-400 px")


def synthetic_label(w, h, phi, offsets, top_left=None, top_right=None, bottom_left=None, bottom_right=None, r=0.0,
                    bow_points=0.0, scatter=0.0, grid=1.0, seed=0, **page_edges):
    """A hand label's outline (vertices, page px (x, y)) of the frame `make_border_page` draws on a page `w` wide and
    `h` high (x then y, as label points are written), drawn by the label rules of `inputs/frame-labels/README.md`.

    offsets: side -> px inward of the page edge, as `make_border_page` (None: no frame there, the outline runs along
        the page's own edge, x = 0 or w, y = 0 or h, rule 5); `<side>_page_edge=True` makes a side the page edge too.
    top_left .. bottom_right: None (square), "fillet" (an arc of radius `r` tangent to both sides, vertices every
        `ARC_STEP` px along it, rule 2) or ("box", du, dv): a legend box `du` px deep across the corner's left/right
        side and `dv` across its top/bottom side, as `make_border_page`'s `box` (three vertices, rule 3).
    bow_points: on every framed side, vertices every `BOW_STEP` px bowed inward by a parabola of this many px at the
        side's middle, zero at its corners (rule 8).
    scatter: each vertex moved by a normal draw of this sd in x and in y (a page-edge coordinate is written exactly);
        0 draws an exact label, `LABEL_SCATTER` a hand's.
    grid: the px grid the coordinates are written on (the training labels are on whole px, or tenths for 1921-1935
        and some 1980-1996 labels); 0 writes them unrounded."""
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

    # each side's line: e = beta for a framed side, the page's own edge otherwise; a box's depth across a page-edge
    # side counts from e = -cos(phi) half, as `make_border_page` draws it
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

    # the walk, clockwise on the page: top-left, the top side, top-right, the right side, bottom-right, the bottom
    # side, bottom-left, the left side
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
