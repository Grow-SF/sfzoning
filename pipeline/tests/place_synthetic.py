"""Synthetic street masks and chances, and made-up sheets for the stitch, for the placement tests
(`tests/test_place_*.py`).

Street masks: every number a builder draws with comes from its arguments, which each test takes from a measured sheet
and names, or from ARM_PX: how far each street runs past its crossing, the measured 1921 crossing spacing (so the
crossing's arms are read on plain street, one street width beyond its junctions, and no arm's own end is shorter than
a street width). Nothing in the pipeline reads it.

Made-up sheets for the stitch: the numbers are test-only numbers, all measured on 1921 (design §20 "Fixtures" lets
fixtures keep them; no pipeline step reads a fixture): pages 2,550 x 3,312 px at 4.7, 5.0 and 5.4 ft/px, overlapping
1,100 ft (a ring) or 1,379 ft (a leaf), crossings on a 277 ft grid jittered by the crossing noise 7.8 ft per axis; for
the joint fit also each sheet's bend (an exponential covariance, 11.1 ft per axis, ell 800 ft), 5% chance pairs uniform
in a 122.5 ft disc, rough starts off by turns, scales and shifts resampled from the 24 measured pairwise corrections,
and the one-line pair (19 ties along 2,667 ft, 11 ft across). The allowance table is 2000 p08's last band
(`fixtures/place/allowance_table_p08_last_band.json`).
"""
import json
import math
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial.distance import cdist

from sfzmaps.place import fingerprint, pairs, stitch
from sfzmaps.place.similarity import Similarity

ARM_PX = 55          # every street runs this far past its crossing: the 1921 crossing spacing, 277 ft (GRID_FT below,
                     # data/place/stitch-first's test layout) at 5.0 ft/px, to a whole px (see the module)


def _band_rows(centre: int, width: int) -> slice:
    """the `width` px rows (or columns) of a street whose middle row is `centre`: an odd width has one middle row;
    an even width has two, `centre` the first of them (a whole-px street's middle then falls half a px past it)"""
    return slice(centre - (width - 1) // 2, centre - (width - 1) // 2 + width)


def plus_mask(size: int, centre: tuple[int, int], width: int) -> np.ndarray:
    """(size, size) bool: two streets `width` px wide, one along the rows and one along the columns, crossing at
    `centre` (row, col) and running to the mask's edges."""
    m = np.zeros((size, size), bool)
    m[_band_rows(centre[0], width), :] = True
    m[:, _band_rows(centre[1], width)] = True
    return m


def band_with_spur(width: int, spur: int) -> np.ndarray:
    """A street `width` px wide along the rows, with a stub of the same width standing `spur` px out of its top edge
    at the middle (a bump when `spur` is shorter than the street is wide, a side street when longer)."""
    arm = ARM_PX
    h, w = arm + width + arm, 2 * arm + width
    m = np.zeros((h, w), bool)
    top = arm                                   # the street's top edge row
    m[top:top + width, :] = True
    m[top - spur:top, _band_rows(w // 2, width)] = True
    return m


def jogged_crossing(width: int, jog: int) -> np.ndarray:
    """A street `width` px wide along the rows, a side street leaving its top edge and another leaving its bottom
    edge `jog` px further along (side streets offset, as where two blocks' lines do not meet)."""
    arm = ARM_PX
    h, w = arm + width + arm, 2 * arm + width + jog
    m = np.zeros((h, w), bool)
    top = arm
    m[top:top + width, :] = True
    up = arm + width // 2
    m[:top, _band_rows(up, width)] = True
    m[top + width:, _band_rows(up + jog, width)] = True
    return m


def chance_with_holes(specks: int, blocks: int, block_px: int) -> np.ndarray:
    """float32 street chance, 1 everywhere but `specks` one-px holes (lettering) and `blocks` square holes
    `block_px` a side (blocks), every hole inside the page and apart from the others. The blocks stand in a row one
    block apart, each speck in the street above its block."""
    h, w = 3 * block_px, (2 * max(blocks, specks) + 1) * block_px
    p = np.ones((h, w), np.float32)
    for i in range(blocks):
        c = (2 * i + 1) * block_px
        p[block_px:2 * block_px, c:c + block_px] = 0.0
    for i in range(specks):
        p[block_px // 2, (2 * i + 1) * block_px + block_px // 2] = 0.0
    return p


def angle_set_close(got, want, tol: float) -> bool:
    """True when `got` and `want` (radians) are the same count and pair off one to one, each pair within `tol` round
    the circle."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    if len(got) != len(want):
        return False
    d = np.abs((got[:, None] - want[None, :] + math.pi) % (2 * math.pi) - math.pi)
    pick = d.argmin(axis=0)
    return len(set(pick.tolist())) == len(want) and bool((d[pick, np.arange(len(want))] <= tol).all())


# ------------------------------------------------------------------ made-up sheets for the stitch (see the module)

FIXTURE = Path(__file__).parent / "fixtures" / "place" / "allowance_table_p08_last_band.json"
PAGE_W, PAGE_H = 2550, 3312        # test-only: page px (measured on 1921)
GRID_FT = 277.0                    # test-only: crossings 277 ft apart (r4)
NOISE_FT = 7.8                     # test-only: crossing noise per axis (r4's 9.2 ft floor as a 2-D median)
OVERLAP_FT = 1100.0                # test-only: the ring overlap (p1)
SCALES = (4.7, 5.0, 5.4)           # test-only: the pages' ft per px (measured on 1921)
LEAF_FT = 1379.0                   # test-only: the leaf's one overlap (p1)
BEND_FT = 11.1                     # test-only: bend per axis (r3: sqrt((19.9^2 - 12.2^2) / 2))
ELL_FT = 800.0                     # test-only: the bend's length, nu 1/2 (r3)
CHANCE = 0.05                      # test-only: the share of chance pairs (p2)
DISC_FT = 122.5                    # test-only: a chance pair's disc, the matcher's candidate radius (p2)
LINE_N, LINE_ALONG_FT, LINE_ACROSS_FT = 19, 2667.0, 11.0     # test-only: the one-line pair 142210 / 149543 (p1)
# test-only: the 24 measured pairwise corrections of the rough starts (spike plan-recon/p2_spreads.json, pairs[*]:
# fit_turn_deg, fit_scale_minus_1, fit_shift_ft)
P2 = ((0.338, -0.00805, 68.1), (-0.122, 0.00266, 35.5), (-0.187, 0.00522, 66.6), (0.067, 0.00307, 61.1),
      (0.189, -0.00764, 7.6), (-0.224, -0.00605, 39.6), (0.064, 0.00064, 31.5), (0.117, -0.00935, 9.7),
      (0.143, -0.00748, 2.6), (0.311, -0.00337, 63.1), (0.376, 0.00457, 20.0), (-0.008, -0.0107, 90.1),
      (0.31, -0.00048, 31.8), (0.845, -0.00251, 21.5), (-0.33, 0.00063, 31.2), (0.336, -0.00666, 51.3),
      (-0.009, -0.0041, 38.0), (0.834, 0.01331, 35.0), (-0.308, -0.00911, 15.2), (0.029, -0.00342, 103.8),
      (0.373, -0.00023, 36.8), (0.302, -0.00112, 85.6), (-0.255, -0.00045, 37.3), (0.131, -0.00715, 14.6))


# made-up seams for seam.pair_seam (the seam's two sides' crossings in ft, as pairs.pair_seams hands them over)
OFFSET_FT = (-26.4, -80.2)     # test-only: seam 317284|325427's offset under the pipeline's rough starts, 84.4 ft
                               # (data/place/stitch-pipeline/pairing-test/tables.txt PART 2)
DRAWN = 0.65                   # test-only: each sheet draws 65% of the crossings (the finder misses 35%, as
                               # test_place_fingerprint._sheet)


def _seam(ground, offset_ft, turn_deg, drawn, area, rng):
    """A and B drawn from the ground crossings: each kept by each sheet with chance `drawn`; A at the ground plus
    N(0, NOISE_FT) per axis, B at c + R(turn)(g - c) + offset plus the same (c the ground's mean); rows shuffled.
    Returns (A, B, area, truth), truth the (i, j) that are one ground crossing."""
    c = ground.mean(0)
    th = math.radians(turn_deg)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    ka = np.flatnonzero(rng.random(len(ground)) < drawn)
    kb = np.flatnonzero(rng.random(len(ground)) < drawn)
    A = ground[ka] + rng.normal(0.0, NOISE_FT, (len(ka), 2))
    B = c + (ground[kb] - c) @ R.T + np.asarray(offset_ft, float) + rng.normal(0.0, NOISE_FT, (len(kb), 2))
    pa, pb = rng.permutation(len(A)), rng.permutation(len(B))
    ga, gb = ka[pa], kb[pb]
    where_b = {int(g): j for j, g in enumerate(gb)}
    truth = {(i, where_b[int(g)]) for i, g in enumerate(ga) if int(g) in where_b}
    return A[pa], B[pb], float(area), truth


def seam_grid(cols, rows, offset_ft, turn_deg=0.0, drawn=DRAWN, seed=0):
    """a seam on a GRID_FT grid of cols x rows ground crossings (area cols x rows x GRID_FT^2); see _seam"""
    g = np.array([(x, y) for x in GRID_FT * np.arange(cols) for y in GRID_FT * np.arange(rows)], float)
    return _seam(g, offset_ft, turn_deg, drawn, cols * rows * GRID_FT ** 2, np.random.default_rng(seed))


def seam_random(n, offset_ft, seed=0):
    """a seam of n ground crossings uniform in a square of side sqrt(n) GRID_FT (one per GRID_FT^2), each drawn by
    both sheets; see _seam"""
    side = math.sqrt(n) * GRID_FT
    rng = np.random.default_rng(seed)
    g = rng.uniform(0.0, side, (n, 2))
    return _seam(g, offset_ft, 0.0, 1.0, side * side, rng)


def seam_line(offset_ft, seed=0):
    """the one-line seam: LINE_N ground crossings evenly along LINE_ALONG_FT (north-south), scattered
    N(0, LINE_ACROSS_FT) across, each drawn by both sheets, area LINE_ALONG_FT x OVERLAP_FT; see _seam"""
    rng = np.random.default_rng(seed)
    g = np.c_[rng.normal(0.0, LINE_ACROSS_FT, LINE_N), np.linspace(0.0, LINE_ALONG_FT, LINE_N)]
    return _seam(g, offset_ft, 0.0, 1.0, LINE_ALONG_FT * OVERLAP_FT, rng)


def allowance_table() -> dict:
    """the allowance table as `Allowances` and `fingerprint.cells_vec` take it, holding p08's last band only"""
    return {"bands": [json.loads(FIXTURE.read_text())["band"]]}


def synth_two_sheets(offset_ft=(0.0, 0.0), seed=0):
    """Two sheets side by side, a west at 4.7 ft/px, b east at 5.0 ft/px, overlapping OVERLAP_FT; 30 ground crossings
    (3 columns x 10 rows of the grid) inside the overlap are drawn by both, every other crossing by one sheet only
    (none within a grid step of the overlap).  b's rough start sits `offset_ft` from b's true placement.  Returns
    (sheets, truth), truth[(sid, index into page_xy)] -> the ground crossing's id."""
    rng = np.random.default_rng(seed)
    sa, sb = 4.7, 5.0
    true_a = Similarity(sa, 0.0, (0.0, PAGE_H * sa))
    bx0 = PAGE_W * sa - OVERLAP_FT
    true_b = Similarity(sb, 0.0, (bx0, PAGE_H * sb))
    ox0, ox1 = bx0, PAGE_W * sa
    gx = ox0 + (OVERLAP_FT - 2 * GRID_FT) / 2 + GRID_FT * np.arange(3)
    gy = 5000.0 + GRID_FT * np.arange(10)
    shared = np.array([(x, y) for x in gx for y in gy])
    sheets, truth = {}, {}
    for sid, T, x0, x1, y1 in (("A", true_a, 0.0, ox1, PAGE_H * sa),
                               ("B", true_b, bx0, bx0 + PAGE_W * sb, PAGE_H * sb)):
        xs = np.arange(x0 + GRID_FT / 2, x1, GRID_FT)
        ys = np.arange(GRID_FT / 2, y1, GRID_FT)
        own = np.array([(x, y) for x in xs for y in ys if not (ox0 - GRID_FT <= x <= ox1 + GRID_FT)])
        ground = np.vstack([shared, own])
        ids = [f"g{k}" for k in range(len(shared))] + [f"{sid}{k}" for k in range(len(own))]
        order = rng.permutation(len(ground))
        drawn = ground[order] + rng.normal(0.0, NOISE_FT, ground.shape)
        page = T.to_page(drawn)
        stiff = T if sid == "A" else Similarity(sb, 0.0, np.asarray(T.shift_ft) + np.asarray(offset_ft, float))
        sheets[sid] = pairs.SheetIn(sid, page, stiff, (PAGE_H, PAGE_W), shapely.box(0, 0, PAGE_W, PAGE_H))
        for n, k in enumerate(order):
            truth[(sid, n)] = ids[k]
    return sheets, truth


def far_sheet_at(scale: float) -> pairs.SheetIn:
    """The sheet "C": a north-up page at `scale` ft/px whose west edge is one of its own page widths east of
    synth_two_sheets' b (no overlap with a or b), its crossings on the GRID_FT grid over its page (drawn by it
    alone)"""
    b_east = PAGE_W * 4.7 - OVERLAP_FT + PAGE_W * 5.0
    T = Similarity(scale, 0.0, (b_east + PAGE_W * scale, PAGE_H * scale))
    lo = T.to_world([[0, PAGE_H]])[0]
    ground = np.array([(lo[0] + x, lo[1] + y) for x in np.arange(GRID_FT / 2, PAGE_W * scale, GRID_FT)
                       for y in np.arange(GRID_FT / 2, PAGE_H * scale, GRID_FT)])
    return pairs.SheetIn("C", T.to_page(ground), T, (PAGE_H, PAGE_W), shapely.box(0, 0, PAGE_W, PAGE_H))


def tied_pair() -> tuple[dict, stitch.Evidence]:
    """synth_two_sheets' a and b and their ties, paired from their rough starts by `pairs.pair_seams` with the
    allowance table"""
    sheets, _ = synth_two_sheets()
    return sheets, stitch.crossing_evidence(
        [t for s in pairs.pair_seams(sheets, fingerprint.cells_vec(allowance_table())) for t in s.ties])


def two_tied_and_one_far() -> tuple[dict, stitch.Evidence]:
    """tied_pair plus "C" (far_sheet_at the layout's largest scale), which shares no crossing with either"""
    sheets, ev = tied_pair()
    return {**sheets, "C": far_sheet_at(SCALES[-1])}, ev


def two_far_apart() -> dict:
    """synth_two_sheets' a and "C" (far_sheet_at 5.0 ft/px): no overlap, no tie"""
    sheets, _ = synth_two_sheets()
    return {"A": sheets["A"], "C": far_sheet_at(SCALES[1])}


def empty_evidence() -> stitch.Evidence:
    """crossing evidence with no tie at all"""
    return stitch.crossing_evidence([])


def _inside(T, g):
    p = T.to_page(g)
    return (p[:, 0] >= 0) & (p[:, 0] <= PAGE_W - 1) & (p[:, 1] >= 0) & (p[:, 1] <= PAGE_H - 1)


def _stiff_start(T, rng):
    """T turned, scaled and shifted about its page centre by a turn, a scale and a shift each resampled from P2,
    signs and direction drawn"""
    turn, scale, shift = (P2[rng.integers(len(P2))][k] for k in range(3))
    th = math.radians(abs(turn)) * rng.choice((-1.0, 1.0))
    f = 1.0 + abs(scale) * rng.choice((-1.0, 1.0))
    phi = rng.uniform(0.0, 2 * math.pi)
    c = T.to_world([(PAGE_W - 1) / 2, (PAGE_H - 1) / 2])[0]
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    origin = c + f * R @ (np.asarray(T.shift_ft) - c) + shift * np.array([math.cos(phi), math.sin(phi)])
    return Similarity(T.scale_ft_per_px * f, T.rotation_rad + th, origin)


def _bend_draw(rng, pts_ft):
    """a bend per axis at pts_ft (m, 2), exponential covariance BEND_FT^2 exp(-d / ELL_FT)"""
    L = np.linalg.cholesky(BEND_FT ** 2 * np.exp(-cdist(pts_ft, pts_ft) / ELL_FT))
    return L @ rng.normal(size=(len(pts_ft), 2))


def build(layout, seed, bend=True, plant=True, ground=None, extra=None):
    """Made-up sheets: layout sid -> (ft per px, x0, y1), each page north up with its top-left corner at (x0, y1) ft
    (its true similarity).  Ground crossings (a GRID_FT grid over everything, or `ground`) inside two or more pages
    are drawn by each: at the true page px pa0 where the true similarity plus the sheet's true bend lands on the
    crossing (the bend drawn per sheet at those points and at `extra` page px), then jittered so that a tie's two ends
    disagree by NOISE_FT per axis (each end NOISE_FT / sqrt 2).  With `plant`, CHANCE of the ties get a b-end uniform
    in a DISC_FT disc round the truth.  Each sheet's rough start is off as _stiff_start.  Returns (sheets, evidence,
    info): info has pa0, pb0 (n, 2) the ties' true page px, planted (n,) bool, truth sid -> Similarity."""
    rng = np.random.default_rng(seed)
    T = {k: Similarity(s, 0.0, (x0, y1)) for k, (s, x0, y1) in layout.items()}
    names = sorted(T)
    if ground is None:
        lo = np.min([T[k].to_world([[0, PAGE_H]])[0] for k in names], 0)
        hi = np.max([T[k].to_world([[PAGE_W, 0]])[0] for k in names], 0)
        gx = np.arange(lo[0] + GRID_FT / 2, hi[0], GRID_FT)
        gy = np.arange(lo[1] + GRID_FT / 2, hi[1], GRID_FT)
        ground = np.array([(x, y) for x in gx for y in gy])
    inside = {k: _inside(T[k], ground) for k in names}
    page0, page, own = {}, {}, {}
    for k in names:
        own[k] = np.flatnonzero(inside[k] & np.logical_or.reduce([inside[o] for o in names if o != k]))
        g = ground[own[k]]
        q = T[k].to_page(g)
        more = np.asarray((extra or {}).get(k, np.zeros((0, 2))), float)
        beta = _bend_draw(rng, np.vstack([q, more]) * T[k].scale_ft_per_px)[:len(q)] if bend else np.zeros_like(g)
        page0[k] = T[k].to_page(g - beta)
        page[k] = page0[k] + rng.normal(0.0, NOISE_FT / math.sqrt(2), q.shape) / T[k].scale_ft_per_px
    where = {k: {int(gid): n for n, gid in enumerate(own[k])} for k in names}
    rows = [(a, b, int(gid)) for x, a in enumerate(names) for b in names[x + 1:]
            for gid in np.flatnonzero(inside[a] & inside[b])]
    planted = np.zeros(len(rows), bool)
    if plant:
        planted[rng.choice(len(rows), size=int(round(CHANCE * len(rows))), replace=False)] = True
    ties, pa0, pb0 = [], [], []
    for t, (a, b, gid) in enumerate(rows):
        i, j = where[a][gid], where[b][gid]
        pb = page[b][j]
        if planted[t]:
            r, phi = DISC_FT * math.sqrt(rng.random()), rng.uniform(0.0, 2 * math.pi)
            pb = page0[b][j] + r * np.array([math.cos(phi), -math.sin(phi)]) / T[b].scale_ft_per_px
        ties.append(pairs.Tie(a, i, b, j, page[a][i].copy(), np.array(pb, float), DISC_FT))
        pa0.append(page0[a][i])
        pb0.append(page0[b][j])
    sheets = {k: pairs.SheetIn(k, page[k], _stiff_start(T[k], rng), (PAGE_H, PAGE_W),
                               shapely.box(0, 0, PAGE_W - 1, PAGE_H - 1)) for k in names}
    info = {"pa0": np.array(pa0), "pb0": np.array(pb0), "planted": planted, "truth": T}
    return sheets, stitch.crossing_evidence(ties), info


def wide(s):
    """a page's width and height in ft at s ft/px"""
    return PAGE_W * s, PAGE_H * s


def synth_layout(seed):
    """a 2 x 2 ring (A B over C D, OVERLAP_FT overlaps) and a leaf E north of B, joined to B alone by LEAF_FT"""
    (wa, ha), (_, hb), (wc, _), (_, he) = wide(4.7), wide(5.0), wide(5.4), wide(5.0)
    layout = {"A": (4.7, 0.0, 0.0), "B": (5.0, wa - OVERLAP_FT, 0.0), "C": (5.4, 0.0, -(ha - OVERLAP_FT)),
              "D": (4.7, wc - OVERLAP_FT, -(hb - OVERLAP_FT)), "E": (5.0, wa, he - LEAF_FT)}
    corners = np.array([[0, 0], [PAGE_W - 1, 0], [0, PAGE_H - 1], [PAGE_W - 1, PAGE_H - 1]], float)
    sheets, ev, info = build(layout, seed, extra={"E": corners})
    ends = np.array([p for s, p in zip(ev.a + ev.b, np.vstack([ev.pa, ev.pb]), strict=True) if s == "E"])
    info["far"] = corners[np.argmax(cdist(corners, ends).min(1))]
    return sheets, ev, info


def synth_chain():
    """A, B, C west to east, OVERLAP_FT overlaps, A and C apart; no chance pairs"""
    (wa, _), (wb, _) = wide(4.7), wide(5.0)
    layout = {"A": (4.7, 0.0, 0.0), "B": (5.0, wa - OVERLAP_FT, 0.0), "C": (5.4, wa + wb - 2 * OVERLAP_FT, 0.0)}
    sheets, ev, _ = build(layout, 1, plant=False)
    return sheets, ev


def synth_two_groups():
    """A-B and C-D, each pair overlapping OVERLAP_FT, the two pairs far apart"""
    wa, ha = wide(4.7)
    layout = {"A": (4.7, 0.0, 0.0), "B": (5.0, wa - OVERLAP_FT, 0.0),
              "C": (4.7, 0.0, -3 * ha), "D": (5.0, wa - OVERLAP_FT, -3 * ha)}
    sheets, ev, _ = build(layout, 2, plant=False)
    return sheets, ev


def synth_one_line():
    """A west, B east, overlapping OVERLAP_FT; their only shared crossings LINE_N along a north-south line
    LINE_ALONG_FT long, LINE_ACROSS_FT across"""
    rng = np.random.default_rng(3)
    wa, ha = wide(4.7)
    layout = {"A": (4.7, 0.0, 0.0), "B": (5.0, wa - OVERLAP_FT, 0.0)}
    x = wa - OVERLAP_FT / 2
    ground = np.c_[x + rng.normal(0.0, LINE_ACROSS_FT, LINE_N),
                   -ha / 2 + np.linspace(-LINE_ALONG_FT / 2, LINE_ALONG_FT / 2, LINE_N)]
    sheets, ev, info = build(layout, 4, plant=False, ground=ground)
    truth = {"b_px_4000_ft_across": info["truth"]["B"].to_page([[x + 4000.0, -ha / 2]])[0],
             "pa0": info["pa0"], "pb0": info["pb0"]}
    return sheets, ev, truth


def small_bent_fit():
    """A west, B east, OVERLAP_FT, bent and with chance pairs, fitted with the measured hyperparameters held"""
    wa, _ = wide(4.7)
    sheets, ev, _ = build({"A": (4.7, 0.0, 0.0), "B": (5.0, wa - OVERLAP_FT, 0.0)}, 5)
    hold = stitch.Hyper(0.5, ELL_FT, BEND_FT ** 2, {"crossings": NOISE_FT ** 2}, {"crossings": CHANCE})
    return stitch.fit_joint(sheets, [ev], bend=True, hold=hold), sheets
