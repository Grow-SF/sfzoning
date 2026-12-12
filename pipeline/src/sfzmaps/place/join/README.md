# Sheet Joiner (`sfzmaps.place.join`)

Stitches the individual scanned sheets of a historic zoning-map series into a single consistent coordinate frame (`M[sheet]`, a 3×3 similarity from each north-up sheet's page pixels into its connected group's root sheet).

```bash
uv run --project pipeline python -m sfzmaps.place.join 1980
```

Outputs are written to `pipeline/data/place/join/<series>/`: `placement-<series>.json` (per-sheet `Similarity` from original scan pixels to EPSG:2227 ft, read via `load_placement`), `mosaic-<series>.jpg` (blended scans), and `world-<series>.jpg` (joined streets over modern SF streets).

## How It Works

Historic zoning atlases are tricky to stitch for two reasons: San Francisco's regular street grid repeats every block (easy to misalign by ±1–2 blocks), and the maps come in two physical layouts — **overlapping** sheets (`1921`–`1975`, `*-height`) that share several blocks of interior streets, and **abutting** sheets (`1980`, `*-zoning`) cut right down a border street.

To handle all 22 series cleanly without hand-picking control points or distorting historic streets, the joiner runs seven steps:

1. **Relative rotations (`match.sheet_turn` → `solve.solve_turns`)**
   Each sheet is oriented north-up and downsampled so streets are ~3 working pixels wide (giving mixed-DPI scans their own grid size). For each pair in `pipeline/inputs/sheet_neighbours.csv`, we compare faded Fourier magnitude spectra to measure relative rotation, then run a robust mixture solve across the whole graph so bad seams drop out.

2. **Coarse street-grid prior (`anchor.anchor_series`)**
   We match each sheet's street crossings against the modern street grid (`today.npz`) via a Gaussian distance field and iterative similarity ICP, starting from the clearest sheet and propagating along neighbour edges. All scales and acceptance thresholds are measured from `today.npz` itself (block spacing, empirical null hit rate, and log-likelihood ratio).
   This gives us photocopy scale ratios and a ~1–2 block search window for each seam. We do **not** place sheets directly on `today.npz`: historic streets shifted and paper warps, so the prior only prevents periodic-grid and open-water jumps. If print-to-print overlapping streets strongly contradict a sheet's prior (for example, 1921/1948 unbuilt tideland streets), that sheet's translation window is dropped automatically.

3. **Pairwise seam maps (`match.pair_at` → `solve.select_anchored_evidence`)**
   Inside each seam's coarse window, we evaluate both overlapping interior streets (`lines`, phase correlation × street agreement) and abutting border edges (`frontier`, outer border + arriving perpendicular streets) and pick whichever signal is stronger for that seam.

4. **Global coarse placement (`solve.solve_mixture`)**
   A two-phase mixture solver combines all pairwise shift maps into one rigid layout: Phase 1 downweights outlier seams, 2-D map consensus rescues any shifted sheet or block, and Phase 2 re-reads sub-pixel shifts from the match maps until everything settles.

5. **Full-resolution crossing fit (`match.match_crossings` → `solve.solve_held`)**
   We lift the coarse layout back to full page resolution and run three rounds of mutual-nearest street-crossing matching and mixture-weighted least squares. This jointly refines every sheet's shift, rotation, and scale strictly from the historic print itself.

6. **Whole-year world placement (`anchor.place_group`)**
   Finally, we lift every sheet's crossings into the joined frame and fit **one** rigid citywide similarity onto `today.npz` (today's + retired street crossings), initialized from Step 2's anchors. Composing that with each sheet's `M[sheet]` and `way_up` quarter-turn yields a `Similarity` (`scan page px -> EPSG:2227 ft`) for every sheet in `placement-<series>.json` without needing per-sheet hand-drawn district boxes.

7. **Coupled crossing-TPS warp (`warp.fit_series` → `warp.write_sheet`)**
   Called by stage `warp-<series>` (`sfzmaps place series <series>`). Starting from Step 6's rigid similarities, each sheet keeps its own smooth mapping rather than pasting sheets into one giant raster:
   - Any sheet with rigid misfit > `0.18 * d_block` runs a fast local chamfer FFT over small X/Y aspect scales (±6% / ±4%) to remove photocopy/scanner aspect stretch.
   - A joint Huber-IRLS affine solve across all sheets (with world match radius capped below `0.48 * d_block` so parallel avenues cannot alias) aligns every sheet to `today.npz` and to its neighbours' overlap crossings.
   - One sparse linear solve (`scipy.sparse.linalg.splu`) fits a coupled discrete thin-plate spline residual grid (~3 blocks/cell) across all sheets simultaneously, minimizing exact discrete bending energy (`Dxx, Dyy, √2 Dxy`) with Tukey-weighted world ties (so moved/historic streets drop to weight 0) and strongly weighted seam ties.
   - Each sheet exports its affine as a 4-corner `SheetTransform` and its smooth TPS residual as a 50-px `Correction` grid (`correction.npz`), then warps `warped.tif` and `warped_paper.tif` directly to `data/warp/<series>/<sheet>/` on CPU.

## Code Layout

- **[run.py](run.py)** — Start here. Linear top-to-bottom orchestration (`join_series`), input loading, `placement-<series>.json` I/O (`load_placement`), and preview rendering.
- **[anchor.py](anchor.py)** — Steps 2 & 6: `CityIndex` over `today.npz`, batched FFT + ICP search, neighbour propagation, prior windows, and whole-group world placement (`place_group`).
- **[match.py](match.py)** — Pairwise matching: 2-D similarity helpers, rotation spectra (`sheet_turn`), `lines` and `frontier` match maps (`pair_at`), and crossing matching (`match_crossings`).
- **[solve.py](solve.py)** — Global graph solvers: rotation EM (`solve_turns`), evidence selection & contradiction pruning, translation mixture + consensus (`solve_mixture`), and crossing refinement (`solve_held`).
- **[warp.py](warp.py)** — Step 7: anisotropic un-stretch, coupled per-sheet affine, coupled sparse discrete TPS (`fit_coupled`), `Correction` export (`sheet_correction`), and per-sheet raster writing (`write_sheet`).
