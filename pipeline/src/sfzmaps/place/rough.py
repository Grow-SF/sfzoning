"""Each sheet's rough start: a similarity (turn, scale, shift) that puts the sheet near its place on today's map, from
its crossings and centre lines, its district and the rest of its series.

What the spike did beside the placement (timings, the TPS through the matches, the check against
`data/warp`) is left out.

  1. The district: each scan's neighbourhoods by name (`inputs/page_kinds.csv`, column `district`, ";" between names)
     and each name's rough box in longitude and latitude (`inputs/districts.csv`: west, south, east, north). The
     district box is the box round the scan's named neighbourhoods, in EPSG:2227 ft (`district_box`). A name may also
     be an atlas section's box (`section_1` ... `section_14`: the ground that section's sheet prints, read from its
     printed edge streets and turned into longitude and latitude with today's streets); the sheets of 1921, 1929, 1935
     and 1948 each name their section.
     The way up: each scan's `way_up` in `inputs/page_kinds.csv`, the quarter turn that brings the map's north to the
     top of the scan as scanned, in degrees counter-clockwise (`fingerprint`'s turn, scan to map): 0 when the scan's
     top is north, 90 when north is at its right edge (the scan is turned a quarter turn counter-clockwise to read
     it), -90 when north is at its left edge. Never 180: owner (2026-11-27), no sheet is scanned upside down. A sheet
     printed with north on the diagonal (Section 8) records the quarter turn that sets its lettering upright; the
     turn is its way up plus its box's print turn (`start_turn`). `way_up_checked` says who recorded it and how (free
     text, as `district_checked`).
  2. The start from what is known (`known_starts`, the owner's method; the stage's start).  The sheets of a series
     are printed at a few shared sizes; where each lies (its box) and how it is turned (its way up and the box's
     print turn, inputs/print_turns.csv) are known; so neither is searched, and the street-crossing matching finds
     only a small shift near the start:
       sizes   each sheet's first spectrum answer against today's streets in its box, as G; the series' groups of G
               by a mixture chosen on leave-one-sheet-out predictive likelihood (`size_groups`); every sheet tries
               every size of its series and its own match decides
       start   the kept frame laid on its box at that size and turn (`frame_on_box`)
       spread  how far such starts fall from where the sheets' two hand-read street corners put them
               (inputs/sheet_anchors.csv), the root mean square per axis over the series' anchored sheets
               (`start_spread`); the corners' only use: they place no sheet and set no size or turn
       match   the vote weighed by a Gaussian of that spread round the start (`fingerprint.local_vote`), the trimmed
               crossing fit (scale and turn free) and the eigenvector match from each spike; the best match score
               is the sheet's start (`local_candidates`)
"""
import csv
import math
from dataclasses import dataclass, field

import numpy as np
import rasterio.features
import shapely
import shapely.geometry
from pyproj import Transformer

from sfzmaps import config
from sfzmaps.place import fingerprint
from sfzmaps.place.placeref import Allowances, City
from sfzmaps.place.similarity import Similarity

# existing need: Lake Merced is right only with 3 step 1 candidates
CANDIDATES = 3             # inherited: §13 row 3/4/5, to be replaced by a measured value (audit row 4)
# inherited: same placements as no budget on the 8 sheets, 50,000 lost one; §13 group 2 (audit row 2, "spectrum and
# vote internals"), to be replaced by a measured value
BUDGET = 200_000
# existing: step 3's own minimum of 4 matched pairs for a placement
MIN_PAIRS = 4              # inherited: §13 row 3/4/5, to be replaced by a measured value (audit row 5)

SIMPLIFY_PX = 2.0          # engineering: outline wiggle below this is dropped (area changes < 0.1%)
EM_TOL = 1e-9                   # inherited: the spike's stop for its EM; the size mixture's EM (`_size_em`) ends
                                # on it
# measure-definition: the values of inputs/page_kinds.csv's `way_up` (quarter turns, degrees counter-clockwise from
# the scan to the map) and the turn each means in `fingerprint`'s convention (radians)
WAY_UP = {"0": 0.0, "90": math.pi / 2, "-90": -math.pi / 2}


# ---------------------------------------------------------------- the district

class MissingDistrict(ValueError):
    """A sheet's district cannot be read from the hand-made inputs (the message names the file to fix)."""


def names() -> dict[str, tuple[float, float, float, float]]:
    """Each district name's box (west, south, east, north), degrees, from inputs/districts.csv. MissingDistrict, naming
    the file, the district and the column, when a cell of the box is missing or not a number."""
    out = {}
    with open(config.INPUTS_DIR / "districts.csv", newline="") as f:
        for r in csv.DictReader(f):
            box = []
            for k in ("west", "south", "east", "north"):
                try:
                    box.append(float(r[k]))
                except (KeyError, TypeError, ValueError):
                    raise MissingDistrict(f"inputs/districts.csv: district {r.get('district')!r}'s `{k}` is "
                                          f"{r.get(k)!r}, not a number of degrees") from None
            out[r["district"]] = tuple(box)
    return out


def annotations() -> dict[str, list[str]]:
    """sid -> the district names of every scan whose inputs/page_kinds.csv row names a district."""
    with open(config.INPUTS_DIR / "page_kinds.csv", newline="") as f:
        return {f"{r['series']}/{r['sheet']}": [n.strip() for n in r["district"].split(";")]
                for r in csv.DictReader(f) if r.get("district")}


class MissingWayUp(ValueError):
    """A sheet's way up cannot be read from inputs/page_kinds.csv (the message names the file and column to fix)."""


def way_up(sid: str) -> float:
    """The recorded way up of a scan: the turn (radians, `fingerprint`'s convention) that brings the map's north to
    the top, from inputs/page_kinds.csv's `way_up` (see the module). MissingWayUp when the scan has no row or no value,
    or a value that is not one of WAY_UP's."""
    with open(config.INPUTS_DIR / "page_kinds.csv", newline="") as f:
        rows = {f"{r['series']}/{r['sheet']}": (r.get("way_up") or "").strip() for r in csv.DictReader(f)}
    value = rows.get(sid, "")
    if not value:
        raise MissingWayUp(f"{sid}: no way up in inputs/page_kinds.csv (its `way_up` column: 0 when the scan's top is "
                           "north, 90 when north is at its right edge, -90 when at its left edge); the rough start "
                           "needs one")
    if value not in WAY_UP:
        raise MissingWayUp(f"{sid}: inputs/page_kinds.csv's `way_up` is {value!r}, not 0, 90 or -90 (quarter turns "
                           "only; no sheet is scanned upside down)")
    return WAY_UP[value]


def district_box(sid: str) -> np.ndarray:
    """The district box of a scan in feet ((lo), (hi)), EPSG:2227. MissingDistrict when the scan has no district in
    inputs/page_kinds.csv, or names one inputs/districts.csv does not hold."""
    ann = annotations()
    if sid not in ann:
        raise MissingDistrict(f"{sid}: no district in inputs/page_kinds.csv (its `district` column names the "
                              "neighbourhoods the scan covers, \";\" between names); the rough start needs one")
    nm = names()
    unknown = [n for n in ann[sid] if n not in nm]
    if unknown:
        raise MissingDistrict(f"{sid}: inputs/districts.csv has no district named "
                              f"{', '.join(repr(n) for n in unknown)} (named in inputs/page_kinds.csv)")
    b = np.array([nm[n] for n in ann[sid]])
    w, s, e, n = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    tr = Transformer.from_crs("EPSG:4326", "EPSG:2227", always_xy=True)
    xs, ys = tr.transform([w, w, e, e], [s, n, s, n])
    return np.array([[min(xs), min(ys)], [max(xs), max(ys)]])


# ---------------------------------------------------------------- one sheet's candidates

@dataclass
class RoughInput:
    """What one sheet's rough start reads: `sid` "<series>/<sheet>"; `scan_xy` (n, 2) its crossings in scan
    coordinates (page px, y up: `crossings.Crossings.scan_xy`); `skeleton` (h, w) bool its street centre lines (image
    rows); `keep` (h, w) bool the frame cut, True where the page is kept (`inputs.frame_cut`)."""
    sid: str
    scan_xy: np.ndarray
    skeleton: np.ndarray
    keep: np.ndarray


# ---------------------------------------------------------------- the kept outline

def kept_outline(mask: np.ndarray) -> shapely.Geometry:
    """The kept area (mask True) as a polygon in page pixels (x, row)."""
    if not mask.any():
        raise ValueError("kept_outline: the frame cut keeps nothing of this page")
    m = mask.astype(np.uint8)
    polys = [shapely.geometry.shape(g) for g, v in rasterio.features.shapes(m, mask=mask) if v == 1]
    return shapely.union_all(polys).simplify(SIMPLIFY_PX)


def short_side_px(kept: shapely.Geometry) -> float:
    # GEOS divides by a zero run when an edge is axis-aligned (every pixel outline has them), which numpy reports as a
    # RuntimeWarning; the rectangle it returns is right, so only that report is silenced
    with np.errstate(divide="ignore", invalid="ignore"):
        rect = shapely.minimum_rotated_rectangle(kept)
    xy = np.asarray(rect.exterior.coords)
    sides = np.hypot(*np.diff(xy, axis=0).T)[:2]
    return float(sides.min())


# ---------------------------------------------------------------- the series

@dataclass
class RoughStart:
    """A sheet's rough start: `similarity` the picked candidate's (page px -> world ft), `pick` its index among the
    sheet's candidates (0 = the best match score), `candidates` how many there were, `pairs` how many crossings the
    picked one matched, `values` per candidate, in the candidates' order: from `known_starts` (the stage's start)
    {score, pairs, size_G, votes, from_start_ft}, best score first, so `pick` is 0."""
    similarity: Similarity
    pick: int
    candidates: int
    pairs: int
    values: list


def similarity_of(pl) -> Similarity:
    """the spike's pl = (ft per px, turn, shift) on scan coordinates (x, -row): world = shift + s R(turn) (x, -row),
    which is Similarity's own convention (shift = the world of page px (0, 0))"""
    return Similarity(float(pl[0]), float(pl[1]), np.asarray(pl[2], float))


# ---------------------------------------------------------------- the start from what is known (the owner's method)

# engineering: a stop for the size mixture's EM, which EM_TOL ends (ten times the spike's 200 rounds); reaching
# it in the chosen number of groups' fit refuses, in a held-out fit it is recorded (`SizeGroups.unsettled`): a fit
# with as many groups as half the sheets collapses its spread and never settles (1921: 7 groups over 13 sheets)
SIZE_EM_ROUNDS = 2000


class MissingPrintTurn(ValueError):
    """A sheet's print turn cannot be read from inputs/print_turns.csv (the message names the file and column)."""


class MissingKeptFrame(ValueError):
    """A sheet's frame cut keeps nothing of its page (the message names the sheet and the frame cut)."""


class MissingAnchors(ValueError):
    """A series has no sheet with hand-read anchors in inputs/sheet_anchors.csv, or a cell of that file is not a number
    (the message names the file)."""


def print_turns() -> dict[tuple[str, str], str]:
    """(district, series) -> the `print_turn` text of each inputs/print_turns.csv row; series "" holds for every
    series that has no row of its own."""
    with open(config.INPUTS_DIR / "print_turns.csv", newline="") as f:
        return {(r["district"].strip(), (r.get("series") or "").strip()): (r.get("print_turn") or "").strip()
                for r in csv.DictReader(f)}


def print_turn(sid: str) -> float:
    """The turn (radians, counter-clockwise) of the sheet's district box's ground on the scan of the sheet its row was
    read on, less that sheet's way up, so the frame's tilt on that scan is included, from inputs/print_turns.csv: the
    row of the box and the sheet's series, else the box's row with an empty series.
    MissingDistrict when the sheet names no district; MissingPrintTurn when a named district has no row, a value that
    is not a number, or the sheet's districts disagree."""
    ann = annotations()
    if sid not in ann:
        raise MissingDistrict(f"{sid}: no district in inputs/page_kinds.csv (its `district` column); the rough start "
                              "needs one")
    series = sid.split("/")[0]
    rows = print_turns()
    values, missing = {}, []
    for name in ann[sid]:
        text = rows.get((name, series), rows.get((name, "")))
        if not text:
            missing.append(name)
            continue
        try:
            values[name] = float(text)
        except ValueError:
            raise MissingPrintTurn(f"{sid}: inputs/print_turns.csv's `print_turn` is {text!r} for {name}, not a "
                                   "number of degrees") from None
    if missing:
        raise MissingPrintTurn(f"{sid}: no print turn in inputs/print_turns.csv (its `print_turn` column, a row for "
                               f"district {', '.join(missing)} with series {series} or none); the rough start needs "
                               "one")
    if len(set(values.values())) > 1:
        raise MissingPrintTurn(f"{sid}: its districts have different print turns in inputs/print_turns.csv's "
                               f"`print_turn` ({values}); the rough start needs one")
    return math.radians(next(iter(values.values())))


def kept_rectangle(kept: shapely.Geometry) -> np.ndarray:
    """(4, 2) the corners of the kept area's minimum rotated rectangle, in scan coordinates (x, -row)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(shapely.minimum_rotated_rectangle(kept).exterior.coords)[:4] * [1, -1]


def start_turn(sid: str) -> float:
    """The sheet's known turn, scan to map (radians): its recorded way up plus its box's print turn."""
    return way_up(sid) + print_turn(sid)


def frame_on_box(ft_per_px: float, turn: float, rect: np.ndarray, box: np.ndarray) -> tuple:
    """The frame laid on its box: (ft per px, turn, shift) with the kept rectangle `rect` (scan coordinates) carried
    to the map at that size and turn, the box round it centred on the box `box` ((lo, hi) ft)."""
    w = fingerprint.apply(ft_per_px, turn, np.zeros(2), rect)
    return (ft_per_px, turn, (box[0] + box[1]) / 2 - (w.min(0) + w.max(0)) / 2)


def anchor_placements() -> dict[str, tuple]:
    """sid -> (ft per px, turn, shift): the similarity through the sheet's two hand-read street corners
    (inputs/sheet_anchors.csv: each corner's px on the scan as scanned and its ground in EPSG:2227 ft).  Used only to
    measure the spread round the frame-on-box starts (`start_spread`): it places no sheet.  MissingAnchors, naming the
    file, the sheet and the column, when a cell of a corner is missing or not a number."""
    out = {}
    with open(config.INPUTS_DIR / "sheet_anchors.csv", newline="") as f:
        for r in csv.DictReader(f):
            v = {}
            for c in (f"a{k}_{q}" for k in (1, 2) for q in ("px_x", "px_y", "ground_x_ft", "ground_y_ft")):
                try:
                    v[c] = float(r[c])
                except (KeyError, TypeError, ValueError):
                    raise MissingAnchors(f"inputs/sheet_anchors.csv: {r.get('series')}/{r.get('sheet')}'s `{c}` is "
                                         f"{r.get(c)!r}, not a number") from None
            P = np.array([[v[f"a{k}_px_x"], -v[f"a{k}_px_y"]] for k in (1, 2)])
            W = np.array([[v[f"a{k}_ground_x_ft"], v[f"a{k}_ground_y_ft"]] for k in (1, 2)])
            out[f"{r['series']}/{r['sheet']}"] = fingerprint.similarity(P, W)
    return out


@dataclass
class SizeGroups:
    """A series' shared sizes: `sizes` the groups' G (ft the kept frame's short side covers), smallest first; `sd_log`
    their shared spread of log G (None with one sheet); `weights` each group's share and `flat_weight` the flat
    share's; `k` the number of groups; `loo` {k: leave-one-sheet-out predictive log density}; `unsettled` {k: how
    many held-out fits of k groups SIZE_EM_ROUNDS stopped before they settled}."""
    sizes: list
    sd_log: float | None
    weights: list
    flat_weight: float
    k: int
    loo: dict
    unsettled: dict = field(default_factory=dict)


def _size_em(v: np.ndarray, k: int, log_u: float) -> tuple:
    """k Gaussians sharing one sd plus a flat share of density exp(log_u) over log G, fitted by EM to v: (means, sd,
    weights with the flat's last, settled: False when SIZE_EM_ROUNDS stopped it, its last values kept)."""
    n = len(v)
    mu = np.quantile(v, (np.arange(k) + 0.5) / k)
    sd = max(float(np.std(v)), 1e-6)            # engineering: a floor against a zero start (every answer equal)
    w = np.full(k + 1, 1.0 / (k + 1))
    prev = -np.inf
    for _ in range(SIZE_EM_ROUNDS):
        lg = -0.5 * ((v[:, None] - mu[None]) / sd) ** 2 - math.log(sd) - 0.5 * math.log(2 * math.pi)
        with np.errstate(divide="ignore"):
            L = np.concatenate([lg + np.log(w[:k])[None], np.full((n, 1), log_u + np.log(w[k]))], 1)
        tot = np.logaddexp.reduce(L, 1)
        ll = float(tot.sum())
        R = np.exp(L - tot[:, None])
        w = np.maximum(R.mean(0), 0.0)
        nk = R[:, :k].sum(0)
        mu = np.where(nk > 0, (R[:, :k] * v[:, None]).sum(0) / np.maximum(nk, 1e-300), mu)   # engineering: no 0/0
        var = float((R[:, :k] * (v[:, None] - mu[None]) ** 2).sum() / max(nk.sum(), 1e-300))
        sd = math.sqrt(var) if var > 0 else sd
        if abs(ll - prev) < EM_TOL:
            return mu, sd, w, True
        prev = ll
    return mu, sd, w, False


def _size_logpdf(x: float, mu: np.ndarray, sd: float, w: np.ndarray, log_u: float) -> float:
    k = len(mu)
    lg = -0.5 * ((x - mu) / sd) ** 2 - math.log(sd) - 0.5 * math.log(2 * math.pi)
    with np.errstate(divide="ignore"):
        return float(np.logaddexp.reduce(np.concatenate([lg + np.log(w[:k]), [log_u + np.log(w[k])]])))


def size_groups(first: list[float], every: list[float]) -> SizeGroups:
    """The sizes a series' sheets share, from each sheet's first spectrum answer G (`first`, one per sheet) and every
    answer of every sheet (`every`): over v = log G of the first answers, a mixture of k Gaussians sharing one spread
    plus a flat share over the span of `every`, fitted by EM; k is the one whose
    leave-one-sheet-out predictive log density is highest (each sheet scored by the mixture fitted to the others),
    for k = 1 ... n - 1.  A size one sheet alone shows predicts no other sheet, so it never wins a group of its own:
    it falls in the flat share.  Nothing is counted or cut.  With one or two sheets there is one group (two sheets
    cannot hold out one and still compare two k).  Refused (RuntimeError) when SIZE_EM_ROUNDS stop the chosen k's
    fit before it settles; a held-out fit stopped so is counted in `unsettled`."""
    v = np.log(np.asarray(first, float))
    lv = np.log(np.asarray(every, float))
    n = len(v)
    if n == 1:
        return SizeGroups([float(first[0])], None, [1.0], 0.0, 1, {})
    log_u = -math.log(lv.max() - lv.min())
    loo, unsettled = {}, {}
    if n > 2:
        for k in range(1, n):
            s = 0.0
            for i in range(n):
                mu, sd, w, settled = _size_em(np.delete(v, i), k, log_u)
                s += _size_logpdf(v[i], mu, sd, w, log_u)
                if not settled:
                    unsettled[k] = unsettled.get(k, 0) + 1
            loo[k] = s
    k = max(loo, key=loo.get) if loo else 1
    mu, sd, w, settled = _size_em(v, k, log_u)
    if not settled or unsettled.get(k):
        raise RuntimeError(f"size_groups: the EM of the chosen {k} size group(s) over {n} sheets did not settle in "
                           f"SIZE_EM_ROUNDS = {SIZE_EM_ROUNDS} rounds; the rough starts are refused")
    order = np.argsort(mu)
    return SizeGroups([float(math.exp(mu[j])) for j in order], float(sd), [float(w[j]) for j in order],
                      float(w[-1]), k, loo, unsettled)


def start_spread(offsets: dict, series: str) -> np.ndarray:
    """(2,) the spread east and north (ft) round the frame-on-box starts: the root mean square, per axis, of the
    anchored sheets' offsets {sid: (east, north)} (kept frame's centre under the frame-on-box start less under the
    anchors' similarity).  MissingAnchors when no sheet of the series is anchored or the spread is not positive."""
    off = np.array([np.asarray(o, float) for o in offsets.values()]).reshape(-1, 2)
    if not len(off):
        raise MissingAnchors(f"{series}: no sheet placed in this series has its two hand-read anchors in "
                             "inputs/sheet_anchors.csv; the spread round the rough starts is measured from them")
    sd = np.sqrt((off ** 2).mean(0))
    if not (np.isfinite(sd).all() and (sd > 0).all()):
        raise MissingAnchors(f"{series}: the spread round the rough starts from inputs/sheet_anchors.csv is {sd} ft, "
                             "not positive on both axes; it needs anchored sheets whose starts are off them")
    return sd


def local_candidates(scan: np.ndarray, laid: list, city: City, allow: Allowances, zone: float, box: np.ndarray,
                     spread: np.ndarray) -> list[dict]:
    """One sheet's local candidates, best match score first: for each size's frame-on-box start (`laid` [(G, pl)]),
    the vote near that start (`fingerprint.local_vote`, its spikes weighed by the Gaussian `spread` round it), the
    trimmed crossing fit from each spike (scale and turn free) and its eigenvector match; candidates with fewer than
    MIN_PAIRS matched crossings are dropped.  Each: {size_G, votes, pl, score, pairs, from_start_ft}."""
    district = fingerprint.District(city.xy, box, zone)
    found = []
    for G, (s0, th, t0) in laid:
        for v, shift in fingerprint.local_vote(fingerprint.turned(scan, s0, th), district, allow.tol, t0, spread,
                                               budget=BUDGET):
            pl = fingerprint.tricp(scan, (s0, th, shift), city.xy, city.tree, allow.keep_share)[0]
            m = fingerprint.match(scan, pl, city.xy, city.tree, allow.cvec)
            if len(m["pairs"]) >= MIN_PAIRS:
                found.append({"size_G": G, "votes": v, "pl": pl, "score": m["score"], "pairs": len(m["pairs"]),
                              "from_start_ft": float(np.hypot(*(np.asarray(shift) - t0)))})
    found.sort(key=lambda r: -r["score"])
    return found


def known_starts(inputs: dict[str, RoughInput], city: City, allow: Allowances) -> tuple[dict[str, RoughStart], dict]:
    """Every sheet's rough start from what is known (the owner's method), the sheets of each series together, in
    sorted sid order.  Per sheet: its box (`district_box`), its turn (`start_turn`), its kept frame and its spectrum
    answers against today's streets in its box (`fingerprint.turn_scale`, CANDIDATES of them, each as G).  Per series:
    its shared sizes (`size_groups` over the sheets' answers) and the spread round the starts (`start_spread`: each
    anchored sheet's frame-on-box start at the size nearest its own first answer, against its anchors).  Per sheet:
    the frame laid on its box at every size of its series (`frame_on_box`), then `local_candidates`; the best match
    score is the start.  Refused by name before any work: a sheet with no way up (MissingWayUp), no district
    (MissingDistrict), no print turn (MissingPrintTurn) or a frame cut that keeps nothing (MissingKeptFrame), and a
    series with no anchored sheet (MissingAnchors); then a sheet with no candidate.  Returns ({sid: RoughStart},
    {series: {sizes, sd_log, k, loo, spread_ft, offsets_ft}})."""
    from sfzmaps.place.streets import frame_cut_path       # streets imports the finder: only for the message

    order = sorted(inputs)
    boxes, turns, kept = {}, {}, {}
    for sid in order:                                       # every refusal before any work
        boxes[sid] = district_box(sid)
        way_up(sid)
        print_turn(sid)
        if not inputs[sid].keep.any():
            series, sheet = sid.split("/")
            raise MissingKeptFrame(f"{sid}: its frame cut keeps nothing of the page ({frame_cut_path(series, sheet)}); "
                                   "run `sfzmaps build frame` or fix its frame labels")
        kept[sid] = kept_outline(inputs[sid].keep)
        turns[sid] = start_turn(sid)
    anchors = anchor_placements()
    by_series: dict[str, list[str]] = {}
    for sid in order:
        by_series.setdefault(sid.split("/")[0], []).append(sid)
    for series, sids in by_series.items():
        if not any(sid in anchors for sid in sids):
            start_spread({}, series)                         # MissingAnchors, naming the file
    zone = fingerprint.zone_ft(city.xy)
    short = {sid: short_side_px(kept[sid]) for sid in order}
    rect = {sid: kept_rectangle(kept[sid]) for sid in order}
    centre = {sid: np.array(kept[sid].centroid.coords[0]) * [1, -1] for sid in order}
    answers = {}
    for sid in order:
        LPd, rm0 = fingerprint.map_log_polar(city.lines, boxes[sid])
        LPs, rs0 = fingerprint.scan_log_polar(inputs[sid].skeleton)
        answers[sid] = [s * short[sid] for _, _, s in fingerprint.turn_scale(LPs, rs0, LPd, rm0, n_top=CANDIDATES)]
        if not answers[sid]:
            raise ValueError(f"{sid}: its street centre lines give no turn and scale against today's streets in its "
                             "box; no rough start")
    out, info = {}, {}
    for series, sids in by_series.items():
        groups = size_groups([answers[sid][0] for sid in sids], [g for sid in sids for g in answers[sid]])
        laid = {sid: [(G, frame_on_box(G / short[sid], turns[sid], rect[sid], boxes[sid])) for G in groups.sizes]
                for sid in sids}
        offsets = {}
        for sid in sids:
            if sid not in anchors:
                continue
            near = min(range(len(groups.sizes)), key=lambda j: abs(math.log(groups.sizes[j] / answers[sid][0])))
            c = centre[sid][None]
            offsets[sid] = fingerprint.apply(*laid[sid][near][1], c)[0] - fingerprint.apply(*anchors[sid], c)[0]
        spread = start_spread(offsets, series)
        for sid in sids:
            found = local_candidates(inputs[sid].scan_xy, laid[sid], city, allow, zone, boxes[sid], spread)
            if not found:
                raise ValueError(f"{sid}: no rough placement candidate with {MIN_PAIRS} or more matched crossings near "
                                 "its frame laid on its box")
            values = [{"score": float(c["score"]), "pairs": int(c["pairs"]), "size_G": float(c["size_G"]),
                       "votes": float(c["votes"]), "from_start_ft": c["from_start_ft"]} for c in found]
            out[sid] = RoughStart(similarity_of(found[0]["pl"]), 0, len(found), int(found[0]["pairs"]), values)
        info[series] = {"sizes_G": groups.sizes, "sd_log": groups.sd_log, "k": groups.k,
                        "loo": {str(k): float(v) for k, v in groups.loo.items()},
                        "loo_unsettled": {str(k): n for k, n in groups.unsettled.items()},
                        "spread_ft": [float(x) for x in spread],
                        "offsets_ft": {sid: [float(x) for x in o] for sid, o in offsets.items()}}
    return out, info
