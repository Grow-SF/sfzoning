"""The placement model's inputs (issue #69, spec "The placement model", "The evidence"), all read from the scan, the
street centre lines, the map year's lots and the raw reads; nothing from an earlier placement.

* `ink_probability`: each page px's chance of being ink, from a two-group Gaussian fit of the page's own grey levels;
* `strokes`: the ink's centre px with their direction, half width, chance of being a thin block line, ink chance, and
  the run of skeleton each is on;
* `frame_cut`, `erased_page`: the frame cut's kept paper and the page after the cut (`data/frame/<series>/<sheet>/`),
  the one page and map area every step reads; `sheets`, `duplicate_scans`, `require_sheet`: the sheets worked on;
* `segments`: the street segments (one per `streets.parquet` row, inactive ones too unless they repeat an active
  one), with the block-side points of the map's year on both faces, each assigned to its nearest segment;
* `reads`: the raw reads of `labels.json`, each with its target in the world (a block's polygon, the centre lines of
  a street of that name), or an empty target when nothing matches (the model's misread part explains it)."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import shapely
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp

from sfzmaps import config, reading
from sfzmaps.anchors import _norm_block, normalize_street
from sfzmaps.districts import read
from sfzmaps.sheetwarp import probabilistic, targets
from sfzmaps.sources.datasf import _street_name

GREY_LEVELS = 256                # engineering: an 8-bit page's grey levels
ROUNDING_VAR = 1.0 / 12.0        # engineering: the variance of rounding to whole grey levels (uniform on one level)
EM_TOL = 1e-12                   # engineering: converged when the log-likelihood per px moves less (float precision)
EM_MAX_ROUNDS = 10_000           # engineering: a bound on run time only; the fit stops at EM_TOL long before
# engineering: the long type words normalize_street strips, as streets.parquet's st_type abbreviations
TYPE_ABBREV = {"STREET": "ST", "AVENUE": "AVE", "BOULEVARD": "BLVD", "ROAD": "RD", "DRIVE": "DR", "COURT": "CT",
               "PLACE": "PL", "LANE": "LN", "TERRACE": "TER", "ALLEY": "ALY", "CIRCLE": "CIR"}


# ---------------------------------------------------------------------------------------------------------------- ink

@dataclass
class ToneFit:
    """The page's two grey-level groups, ink first: `mean`, `sd` and `share` (2,), and `p_level` (256,), each grey
    level's chance of being ink."""
    mean: np.ndarray
    sd: np.ndarray
    share: np.ndarray
    p_level: np.ndarray
    rounds: int


def _gauss_log(v: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    return -0.5 * (v[:, None] - mean[None]) ** 2 / var[None] - 0.5 * np.log(2 * np.pi * var[None])


def ink_probability(page: np.ndarray) -> tuple[np.ndarray, ToneFit]:
    """Each px's chance of being ink (float32, the page's shape) and the fit it comes from: two Gaussian groups fitted
    to the page's grey-level histogram by EM. The start splits the histogram at its mean (a start only: EM moves
    off it). Each group's variance is floored at 1/12, the variance of rounding to whole grey levels, so a group on
    one level (a 1-bit scan) stays a proper density."""
    page = np.asarray(page)
    if page.dtype != np.uint8:
        raise ValueError(f"ink_probability needs an 8-bit grey page, got {page.dtype}")
    hist = np.bincount(page.ravel(), minlength=GREY_LEVELS).astype(np.float64)
    v = np.arange(GREY_LEVELS, dtype=np.float64)
    if np.count_nonzero(hist) < 2:
        raise ValueError("the page has one grey level: there are no two tones to fit")
    total = hist.sum()
    low = v <= (hist * v).sum() / total
    resp = np.c_[low, ~low].astype(np.float64)
    ll_prev = -np.inf
    rounds = 0
    for rounds in range(1, EM_MAX_ROUNDS + 1):
        c = resp * hist[:, None]
        n = c.sum(0)
        share = n / total
        mean = (c * v[:, None]).sum(0) / n
        var = np.maximum((c * (v[:, None] - mean) ** 2).sum(0) / n, ROUNDING_VAR)
        lj = np.log(share)[None] + _gauss_log(v, mean, var)
        lz = logsumexp(lj, axis=1)
        resp = np.exp(lj - lz[:, None])
        ll = float((hist * lz).sum() / total)
        if ll - ll_prev < EM_TOL:
            break
        ll_prev = ll
    ink = int(np.argmin(mean))
    order = [ink, 1 - ink]
    p_level = resp[:, ink]
    fit = ToneFit(mean=mean[order], sd=np.sqrt(var[order]), share=share[order], p_level=p_level, rounds=rounds)
    return p_level.astype(np.float32)[page], fit


# ------------------------------------------------------------------------------------------------------------ strokes

@dataclass
class Strokes:
    """The ink's centre px (`rows`, `cols`, row-major order) with, at each: `direction_deg` (0-180, the way the ink
    runs), `half_width` (px), `thin` (the chance of being a thin block line: the thin group of the stroke widths'
    two-group fit), `ink` (p_ink there) and `stroke_id` (the skeleton run it is on)."""
    rows: np.ndarray
    cols: np.ndarray
    direction_deg: np.ndarray
    half_width: np.ndarray
    thin: np.ndarray
    ink: np.ndarray
    stroke_id: np.ndarray


def _stroke_ids(skeleton: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """The skeleton's runs, 8-connected and split at branch points. A diagonal step between two px that also share
    a skeleton 4-neighbour is the same connection twice and is dropped, so a run's px have at most two neighbours
    and a branch point is a px with three or more. Branch px join the run of their lowest-numbered neighbour."""
    h, w = skeleton.shape
    n = len(rows)
    key = rows.astype(np.int64) * w + cols
    a_list, b_list = [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r2, c2 = rows + dr, cols + dc
        ok = (r2 < h) & (c2 >= 0) & (c2 < w)
        ok[ok] = skeleton[r2[ok], c2[ok]]
        if dr and dc:                                  # diagonal: dropped when a shared 4-neighbour is skeleton
            ok[ok] &= ~(skeleton[rows[ok], cols[ok] + dc] | skeleton[rows[ok] + dr, cols[ok]])
        a = np.nonzero(ok)[0]
        a_list.append(a)
        b_list.append(np.searchsorted(key, r2[a].astype(np.int64) * w + c2[a]))
    a, b = np.concatenate(a_list), np.concatenate(b_list)
    degree = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    branch = degree >= 3
    run_edge = ~branch[a] & ~branch[b]
    g = coo_matrix((np.ones(run_edge.sum()), (a[run_edge], b[run_edge])), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    sid = np.full(n, -1, np.int64)
    _, sid[~branch] = np.unique(comp[~branch], return_inverse=True)
    while True:                                        # branch px take a labelled neighbour's run, lowest first
        best = np.full(n, np.iinfo(np.int64).max)
        for u, t in ((a, b), (b, a)):
            m = branch[t] & (sid[t] < 0) & (sid[u] >= 0)
            np.minimum.at(best, t[m], sid[u[m]])
        got = best < np.iinfo(np.int64).max
        if not got.any():
            break
        sid[got] = best[got]
    rest = sid < 0                                     # branch clusters with no run beside them: a run of their own
    if rest.any():
        both = rest[a] & rest[b]
        g = coo_matrix((np.ones(both.sum()), (a[both], b[both])), shape=(n, n))
        _, comp = connected_components(g, directed=False)
        _, sid[rest] = np.unique(comp[rest], return_inverse=True)
        sid[rest] += sid[~rest].max() + 1 if (~rest).any() else 0
    return sid


def strokes(p_ink: np.ndarray, keep: np.ndarray) -> Strokes:
    """The ink's centres on kept paper (`keep`, the frame cut): the skeleton of `p_ink > 0.5`, the more likely class
    under equal costs, inside `keep` (`targets.ink_centres`: direction and half width there); each centre's chance of
    being a thin block line from the stroke widths' two-group fit (`probabilistic.stroke_width_groups`)."""
    if p_ink.shape != keep.shape:
        raise ValueError(f"p_ink {p_ink.shape} and keep {keep.shape} differ in shape")
    centres = targets.ink_centres((p_ink > 0.5) & keep)
    rows, cols = np.nonzero(centres.skeleton)
    if len(rows):
        thin = probabilistic.stroke_width_groups(2.0 * centres.half_width)[0]
    else:
        thin = np.zeros(0)
    return Strokes(rows=rows, cols=cols, direction_deg=np.asarray(centres.direction, np.float64),
                   half_width=np.asarray(centres.half_width, np.float64), thin=np.asarray(thin, np.float64),
                   ink=p_ink[rows, cols].astype(np.float64),
                   stroke_id=_stroke_ids(centres.skeleton, rows, cols))


# ------------------------------------------------------------------------- the frame cut, the erased page, the sheets

def _frame_dir(series: str, sheet: str) -> Path:
    return config.DATA_DIR / "frame" / series / sheet


def _frame_image(series: str, sheet: str, name: str) -> np.ndarray:
    """a frame-cut image of the sheet (`data/frame/<series>/<sheet>/<name>`) as grey, checked against the page's
    shape: refused when it is missing (never a fall back to the whole page) or of another size"""
    path = _frame_dir(series, sheet) / name
    if not path.exists():
        raise FileNotFoundError(f"{series}/{sheet}: no {name} at {path}: run `sfzmaps frame` to make the frame cut")
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"{series}/{sheet}: {path} is not a readable image")
    with Image.open(config.WORK_DIR / series / sheet / "page.png") as im:
        page_shape = (im.size[1], im.size[0])
    if img.shape != page_shape:
        raise ValueError(f"{series}/{sheet}: {name} has shape {img.shape}, the page's shape is {page_shape}: "
                         "run `sfzmaps frame` again")
    return img


def frame_cut(series: str, sheet: str) -> np.ndarray:
    """(h, w) bool, the page's shape: True where the page is kept (`outside.png` is zero there), False where the frame
    cut deleted it. A deleted area is not observed: nothing printed or unprinted there."""
    return _frame_image(series, sheet, "outside.png") == 0


def erased_page(series: str, sheet: str) -> np.ndarray:
    """(h, w) uint8 grey: the page after the frame cut (`erased.png`), the one page every step reads"""
    return _frame_image(series, sheet, "erased.png")


def duplicate_scans(series: str) -> dict[str, str]:
    """dropped sheet -> the kept sheet, from `inputs/<series>/duplicate_scans.csv` (columns sheet, kept, reason);
    {} when the series has no such file"""
    path = config.INPUTS_DIR / series / "duplicate_scans.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {row["sheet"].strip(): row["kept"].strip() for row in csv.DictReader(f)}


def require_sheet(series: str, sheet: str) -> None:
    """Refuse a sheet that is a listed duplicate scan, naming the scan that is kept."""
    kept = duplicate_scans(series).get(sheet)
    if kept is not None:
        raise ValueError(f"{series}/{sheet} is a duplicate scan of {kept}: work on {kept}")


def sheets(series: str) -> list[str]:
    """The series' sheets that have a page, today's placement and a frame cut, less the duplicate scans, sorted."""
    from sfzmaps.place import measures                 # the reference module owns where today's placement lives
    dup = duplicate_scans(series)
    return sorted(s for s in measures.today_sheets(series)
                  if s not in dup and (_frame_dir(series, s) / "outside.png").exists())


# ------------------------------------------------------------------------------------------------- today's street grid

@lru_cache(maxsize=2)
def _year_lots(series: str) -> gpd.GeoDataFrame:
    """the lots of the series' year"""
    return read.load_parcels(year=read.series_year(series))


def _node_pair(f, t) -> frozenset | None:
    """a row's two nodes, unordered; None when either is missing"""
    ends = [str(v).strip() for v in (f, t) if v is not None and not (isinstance(v, float) and np.isnan(v))]
    ends = [e for e in ends if e and e.lower() != "nan"]
    return frozenset(ends) if len(ends) == 2 else None


def _distinct_rows(s: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Every row of streets.parquet, active or not (older maps print streets gone today), less the inactive rows
    that are an active row again: the same `cnn`, or the same unordered node pair (`f_node_cnn`, `t_node_cnn`). A
    structural test, no distance."""
    active = s["active"].astype(str).str.lower() == "true"
    cnn = s["cnn"].astype(str)
    pairs = [_node_pair(f, t) for f, t in zip(s["f_node_cnn"], s["t_node_cnn"])]
    live_cnn = set(cnn[active])
    live_pairs = {p for p, a in zip(pairs, active) if a and p is not None}
    dup = np.array([not a and (c in live_cnn or (p is not None and p in live_pairs))
                    for a, c, p in zip(active, cnn, pairs)], bool)
    return s[~dup].reset_index(drop=True)


@lru_cache(maxsize=1)
def _streets() -> gpd.GeoDataFrame:
    """the street centre lines (EPSG:2227 ft): every streets.parquet row but an inactive copy of an active one"""
    return _distinct_rows(gpd.read_parquet(config.REF_DIR / "streets.parquet"))


@dataclass
class Segments:
    """The street segments, one per `streets.parquet` row kept by `_distinct_rows` (between its two nodes):
    `seg_id` (the row's cnn), `street_class` (its `st_type`, "" when blank) and `centre` (its centre line, ft), each
    (m,). The block-side
    points of the map's year, `step_ft` apart along each side: `face_pts` (n, 2) ft, `face_tan` (n, 2) the side's
    unit direction there, `face_seg` (n,) the index (into the m segments) of the nearest centre line, and `order`
    (n,) the point's position along that centre line (ft from its start)."""
    seg_id: np.ndarray
    street_class: np.ndarray
    centre: np.ndarray
    face_pts: np.ndarray
    face_tan: np.ndarray
    face_seg: np.ndarray
    order: np.ndarray


def _along(line, step_ft: float) -> tuple[np.ndarray, np.ndarray]:
    """points step_ft apart along a line from its start, and the unit direction of the edge each lies on"""
    xy = np.asarray(line.coords, np.float64)[:, :2]
    d = np.diff(xy, axis=0)
    seg_len = np.hypot(d[:, 0], d[:, 1])
    cum = np.r_[0.0, np.cumsum(seg_len)]
    at = np.arange(0.0, cum[-1], step_ft)
    i = np.clip(np.searchsorted(cum, at, side="right") - 1, 0, len(d) - 1)
    pts = xy[i] + ((at - cum[i]) / seg_len[i])[:, None] * d[i]
    return pts, d[i] / seg_len[i][:, None]


def _face_points(lots: gpd.GeoDataFrame, area_world, step_ft: float) -> tuple[np.ndarray, np.ndarray]:
    near = lots[lots.intersects(area_world)]
    if not len(near):
        return np.zeros((0, 2)), np.zeros((0, 2))
    blocks = near.dissolve(by="block_num").geometry
    pts, tan = [np.zeros((0, 2))], [np.zeros((0, 2))]
    for edge in blocks.boundary.intersection(area_world):
        for part in shapely.get_parts(edge):
            if part.geom_type == "LineString" and part.length > 0:
                p, t = _along(part, step_ft)
                pts.append(p)
                tan.append(t)
    return np.concatenate(pts), np.concatenate(tan)


def segments(series: str, area_world, step_ft: float) -> Segments:
    """The street segments (`_streets`) over `area_world` (a shapely geometry, EPSG:2227 ft), with the map year's
    block sides on both faces: every point of a block side, `step_ft` apart, goes to the segment whose centre line
    is nearest, so a street between two blocks carries the points of both. The segments are those crossing the
    area plus any a point there is nearest to."""
    streets = _streets()
    lines = np.asarray(streets.geometry.values, dtype=object)
    if not len(lines):
        raise ValueError("no street centre lines to place against")
    pts, tan = _face_points(_year_lots(series), area_world, step_ft)
    nearest = np.zeros(len(pts), np.int64)
    if len(pts):
        hit = shapely.STRtree(lines).query_nearest(shapely.points(pts), all_matches=False)
        nearest[hit[0]] = hit[1]
    rows = np.union1d(np.nonzero(shapely.intersects(lines, area_world))[0], nearest)
    face_seg = np.searchsorted(rows, nearest)
    centre = np.asarray(lines[rows], dtype=object)
    order = shapely.line_locate_point(centre[face_seg], shapely.points(pts)) if len(pts) else np.zeros(0)
    st = streets["st_type"].iloc[rows]
    return Segments(seg_id=streets["cnn"].iloc[rows].astype(str).to_numpy(dtype=object),
                    street_class=st.where(st.notna(), "").astype(str).to_numpy(dtype=object),
                    centre=centre, face_pts=pts, face_tan=tan, face_seg=face_seg, order=np.asarray(order, float))


# ------------------------------------------------------------------------------------------------------------- reads

@dataclass
class Read:
    """One raw read of labels.json: `kind` (block_number, street_name or place_name), `text`, `page_xy` (x, y px),
    `confidence`; a block number's `block_poly` (the year's block of that number, or None) and a street name's
    `street_lines` (every centre line of that name, or []). An empty target is a misread."""
    kind: str
    text: str
    page_xy: np.ndarray
    confidence: float
    block_poly: object | None = None
    street_lines: list = field(default_factory=list)


Reads = list[Read]


def _lines_by_name() -> dict[str, list]:
    """normalised street name -> its centre lines with their type, (line, st_type), in file order (the rows
    `_streets` keeps)"""
    s = _streets()
    out: dict[str, list] = {}
    types = s["st_type"].where(s["st_type"].notna(), "").astype(str).str.upper().str.strip()
    for street, name, typ, g in zip(s["street"], s["streetname"], types, s.geometry):
        if g is not None and not g.is_empty:
            out.setdefault(_street_name(street, name), []).append((g, typ))
    return out


def _read_type(text: str) -> str | None:
    """the street type a read names, as streets.parquet's st_type ('20TH AVE' -> 'AVE', 'X AVENUE' -> 'AVE'), or
    None when it names none: the type word `normalize_street` strips"""
    full = normalize_street(text, strip_type=False)
    if full == normalize_street(text):
        return None
    last = full.split()[-1]
    return TYPE_ABBREV.get(last, last)


def _block_key(text: str) -> str:
    """a block read in the lots' block_num form: digits then any letters becomes four digits plus the letters ('256T'
    -> '0256T'); any other text ('A2999') comes back as it is, matches no block_num, and the digits decide"""
    t = "".join(ch for ch in str(text).upper() if ch.isalnum())
    m = re.fullmatch(r"(\d+)([A-Z]*)", t)
    return _norm_block(m[1]) + m[2] if m else t


def _block_polys(lots: gpd.GeoDataFrame, texts: list[str]) -> dict[str, object]:
    """read text -> the year's block of that number: the lots of that exact block_num dissolved; with no exact
    match, every block whose digits are the read's ('2999' finds 2999 and 2999A); None when there is none"""
    nums = lots["block_num"].astype(str).reset_index(drop=True)
    by_num, by_digits = nums.groupby(nums).indices, nums.groupby(nums.map(_norm_block)).indices
    geoms = np.asarray(lots.geometry.values, dtype=object)
    out: dict[str, object] = {}
    for text in texts:
        if not any(ch.isdigit() for ch in text):
            out[text] = None
            continue
        pick = by_num.get(_block_key(text))
        if pick is None:
            pick = by_digits.get(_norm_block(text))
        out[text] = shapely.union_all(geoms[pick]) if pick is not None else None
    return out


def reads(series: str, sheet: str) -> Reads:
    """The raw reads of `data/work/<series>/<sheet>/labels.json`, in file order, each with its world target. A street
    name goes through `normalize_street` ('ST.', 'AVE', ordinals) and is matched to the street names; a block number
    to the year's lots. A read that matches nothing is kept with an empty target."""
    labels = reading.load_labels(config.WORK_DIR / series / sheet / "labels.json")
    blocks = [lb.text for lb in labels if lb.kind == "block_number"]
    polys = _block_polys(_year_lots(series), sorted(set(blocks))) if blocks else {}
    by_name = _lines_by_name() if any(lb.kind == "street_name" for lb in labels) else {}
    out: Reads = []
    for lb in labels:
        r = Read(kind=lb.kind, text=lb.text, page_xy=np.array([lb.x, lb.y], np.float64),
                 confidence=float(lb.confidence))
        if lb.kind == "block_number":
            r.block_poly = polys.get(lb.text)
        elif lb.kind == "street_name":
            # a read that names a type takes that type's lines and lines of no recorded type (unknown, not different)
            typ = _read_type(lb.text)
            r.street_lines = [g for g, t in by_name.get(normalize_street(lb.text), [])
                              if typ is None or t in (typ, "")]
        out.append(r)
    return out
