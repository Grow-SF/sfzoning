"""Join a year's scanned zoning-map sheets print to print from `inputs/sheet_neighbours.csv`.

Run from `pipeline/`:

    uv run python -m sfzmaps.place.join 1980
    uv run python -m sfzmaps.place.join 1960 --evidence auto
    uv run python -m sfzmaps.place.join 1980 --no-prior

Steps:
1. Rotation at unit working scale (`fourier.sheet_turn`, `solve.solve_turns`): per-sheet working scales
   (`sheets.working_scales`), log-polar FFT magnitude correlation within `|turn| <= TURN_MAX_DEG` (60 deg),
   heteroscedastic curvature-weighted EM with variance clamped to `[floor2, span^2/12]`, anchored-neighbour 1-D
   log-lift consensus, local-peak re-read, and a second curvature-weighted EM solve.
1b. Optional automatic coarse global prior (`anchor.anchor_series`, enabled unless `--no-prior` or `today.npz` is
   absent): matches each sheet's street crossings against `data/placeref/today.npz` via a single-FFT Chamfer field,
   neighbour-frame compass propagation, and similarity ICP (zero control points).  Provides photocopy/camera scale
   ratios (preserving Step 1's print-to-print rotations within +-2.5 deg) and ~1-block search windows for Step 2;
   Steps 3-4 remain strictly print-to-print.
2. Match map with automatic evidence detection (`fourier.surface_for`, `solve.join_series`): evaluates both
   overlapping street interiors (`lines`: phase correlation x street-ink agreement x `depth_weight`) and abutting
   two-channel outer frontiers (`frontier`: outer street frontier `F` + zero-mean inward-arriving perpendicular-street
   density `T` over `stub_len = 4 * margin`), choosing by signal-to-background ratio (and per-pair hybrid selection
   inside each coarse prior window when Step 1b is active).
3. Global shift solve (`mixture.choose`, `mixture.solve`): Phase 1 distinctness-weighted Gaussian + uniform mixture EM
   on top peaks, 2-D dilated excess-score map consensus (`_consensus_2d`) for conflicted sheets, and Phase 2
   alternating 2-D match-map re-read and weighted least squares with full peak-strength priors.
4. Crossing fit (`crossings.match_crossings`, `crossings.solve_held`): three rounds of mutual-nearest street-crossing
   matching within half the seam's shortest street repeat and per-crossing Gaussian + uniform-disc mixture WLS.
"""
from __future__ import annotations

from .anchor import CityIndex, SheetAnchor, anchor_series, load_city_index, pair_prior, window_pair_res
from .crossings import match_crossings, solve_held
from .fourier import frontier_pics, frontier_surface, pair_at, sheet_turn, surface_for
from .sheets import neighbour_edges, working_scales
from .solve import join_series, solve_turns

__all__ = [
    "CityIndex",
    "SheetAnchor",
    "anchor_series",
    "frontier_pics",
    "frontier_surface",
    "join_series",
    "load_city_index",
    "match_crossings",
    "neighbour_edges",
    "pair_at",
    "pair_prior",
    "sheet_turn",
    "solve_held",
    "solve_turns",
    "surface_for",
    "window_pair_res",
    "working_scales",
]
