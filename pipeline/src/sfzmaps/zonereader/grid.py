"""The solver's grid: one raster over the city that the merged page, the lots and the walls share.  EPSG:2227 feet,
4 ft per px, north up, top-left corner at (X0, Y1).  Grid px (col, row) covers x from X0 + 4 col to X0 + 4 (col + 1)
and y from Y1 - 4 (row + 1) to Y1 - 4 row; its centre is `to_map((col + 0.5, row + 0.5))`.

Also what every part of the solver reads the same way: which page px are ink (INK_BELOW), and the split of the city
into the four quarters that the fits hold out in turn (QUARTER_SPLIT, `quarter_of`)."""
import numpy as np

X0 = 5979300.0      # x of the grid's left edge, ft
Y1 = 2124100.0      # y of the grid's top edge, ft
FT_PER_PX = 4.0
WIDTH = 11900       # columns
HEIGHT = 9825       # rows

INK_BELOW = 128     # a page px darker than this is ink (the frame, the merged page and the text detector alike)
# The split of the city into four quarters, EPSG:2227 ft: the median centroid (x, y) of the scored lots of the first
# 2000 run, kept so held-out numbers compare with it.  East is x >= split, north is y >= split.
QUARTER_SPLIT = (6000180.818639896, 2101727.4853113447)


def to_grid(xy) -> np.ndarray:
    """Map points (..., 2) in EPSG:2227 ft -> grid (col, row), as floats: col = (x - X0) / 4, row = (Y1 - y) / 4."""
    xy = np.asarray(xy, float)
    return np.stack([(xy[..., 0] - X0) / FT_PER_PX, (Y1 - xy[..., 1]) / FT_PER_PX], -1)


def to_map(colrow) -> np.ndarray:
    """Grid (col, row) (..., 2) -> map points in EPSG:2227 ft; the inverse of to_grid."""
    cr = np.asarray(colrow, float)
    return np.stack([X0 + cr[..., 0] * FT_PER_PX, Y1 - cr[..., 1] * FT_PER_PX], -1)


# Deterministic 16-leaf Spatial K-D Tree partition of San Francisco (4 leaves per fold 0..3).
# Recursive alternating X/Y cuts snapped into empty gaps near label medians reduce seam crossings ~5x vs a
# 16x16 grid (<1% of audited boxes touch any cut) while keeping all 4 folds tightly balanced across dense
# downtown/SOMA/Chinatown and outer neighborhoods.  Each tuple is `(xmin, ymin, xmax, ymax, fold)` in EPSG:2227 ft.
OCR_KDTREE_VERSION = 1
OCR_KDTREE_LEAVES: tuple[tuple[float, float, float, float, int], ...] = (
    (5979300.0, 2084800.0, 5994156.3, 2101584.8, 1),
    (5979300.0, 2101584.8, 5994156.3, 2108118.7, 2),
    (5994156.3, 2084800.0, 6001270.4, 2098006.3, 2),
    (5994156.3, 2098006.3, 6001270.4, 2108118.7, 3),
    (5979300.0, 2108118.7, 5993548.5, 2111829.2, 0),
    (5979300.0, 2111829.2, 5993548.5, 2124100.0, 0),
    (5993548.5, 2108118.7, 6001270.4, 2112237.8, 3),
    (5993548.5, 2112237.8, 6001270.4, 2124100.0, 2),
    (6001270.4, 2084800.0, 6010951.8, 2099463.4, 0),
    (6001270.4, 2099463.4, 6010951.8, 2105235.2, 1),
    (6010951.8, 2084800.0, 6026900.0, 2094531.3, 1),
    (6010951.8, 2094531.3, 6026900.0, 2105235.2, 3),
    (6001270.4, 2105235.2, 6007818.6, 2113438.4, 2),
    (6001270.4, 2113438.4, 6007818.6, 2124100.0, 1),
    (6007818.6, 2105235.2, 6026900.0, 2115941.7, 0),
    (6007818.6, 2115941.7, 6026900.0, 2124100.0, 3),
)


def ocr_fold_leaves(fold: int | None = None) -> tuple[tuple[float, float, float, float, int], ...]:
    """Return all K-D tree leaf rectangles `(xmin, ymin, xmax, ymax, fold)`, optionally filtered to `fold`."""
    if fold is None:
        return OCR_KDTREE_LEAVES
    return tuple(lf for lf in OCR_KDTREE_LEAVES if lf[4] == int(fold))


def quarter_of(xy: np.ndarray) -> np.ndarray:
    """The quarter of each map point (n, 2): nw 0, ne 1, sw 2, se 3 (int8)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    east = xy[:, 0] >= QUARTER_SPLIT[0]
    north = xy[:, 1] >= QUARTER_SPLIT[1]
    return (np.where(north, 0, 2) + east).astype(np.int8)


def ocr_fold_of(xy: np.ndarray) -> np.ndarray:
    """Deterministic 16-leaf Spatial K-D Tree holdout fold `0..3` (int8) for map points `(n, 2)` in EPSG:2227 ft."""
    pts = np.asarray(xy, float).reshape(-1, 2)
    if len(pts) == 0:
        return np.empty(0, dtype=np.int8)
    x = np.clip(pts[:, 0], X0, X0 + WIDTH * FT_PER_PX - 1e-6)
    y = np.clip(pts[:, 1], Y1 - HEIGHT * FT_PER_PX, Y1 - 1e-6)
    out = np.zeros(len(pts), dtype=np.int8)
    for x0, y0, x1, y1, f in OCR_KDTREE_LEAVES:
        m = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        out[m] = f
    return out
