# Sheet Placement & Warping (`sfzmaps.place`)

Extracts street crossings from scanned zoning maps, stitches each series into one citywide frame, and warps every sheet onto today's map with a coupled crossing-TPS warp.

```bash
uv run --project pipeline sfzmaps place series 1980          # full stage warp-1980
uv run --project pipeline python -m sfzmaps.place.join 1980  # rigid join + preview JPEGs
```

## Code Layout

- **[data.py](data.py)** — Shared lightweight formats and input loaders (`Crossings`, `City`, `Similarity`, deterministic `.npz` I/O, frame cuts, `way_up`, `duplicate_scans`, district boxes).
- **[streets.py](streets.py)** — Stage `streets-<series>`: runs the street finder, builds the street skeleton, and writes `data/streets/<series>/<sheet>.npz`.
- **[reference.py](reference.py)** — Stage `place-reference`: builds modern + retired SF street crossings (`data/placeref/today.npz`) from DataSF streets.
- **[join.py](join.py)** — Steps 1–6: pairwise rotation spectra & rotation EM, coarse street-grid anchoring (`CityIndex`), overlapping `lines` / abutting `frontier` seam maps, global translation mixture + 2-D consensus, full-resolution crossing refinement, whole-group world placement (`placement-<series>.json`), and preview rendering.
- **[warp.py](warp.py)** — Step 7 & stage `warp-<series>`: per-sheet anisotropic un-stretch, coupled Huber-IRLS affine, sparse coupled discrete thin-plate spline (`splu`), 50-px `Correction` grid export, parallel raster writing (via `sfzmaps.warp`), and atomic swap of `data/warp/<series>/` + `data/stitch/<series>/`.
- **[look.py](look.py)** — Diagnostic visual checks (`sfzmaps place look`), kept outside all DVC stage closures.

## How Placement & Warping Work

Historic zoning atlases are tricky to stitch for two reasons: San Francisco's regular street grid repeats every block (easy to misalign by ±1–2 blocks), and the maps come in two physical layouts — **overlapping** sheets (`1921`–`1975`, `*-height`) that share several blocks of interior streets, and **abutting** sheets (`1980`, `*-zoning`) cut right down a border street.

To handle all 22 series cleanly without hand-picking control points or distorting historic streets, `join.py` and `warp.py` run seven steps:

1. **Relative rotations (`join.sheet_turn` → `join.solve_turns`)**
   Each sheet is oriented north-up and downsampled so streets are ~3 working pixels wide (giving mixed-DPI scans their own grid size). For each pair in `pipeline/inputs/sheet_neighbours.csv`, we compare faded Fourier magnitude spectra to measure relative rotation, then run a robust mixture solve across the whole graph so bad seams drop out.

2. **Coarse street-grid prior (`join.anchor_series`)**
   We match each sheet's street crossings against the modern street grid (`today.npz`) via a Gaussian distance field and iterative similarity ICP, starting from the clearest sheet and propagating along neighbour edges. All scales and acceptance thresholds are measured from `today.npz` itself (block spacing, empirical null hit rate, and log-likelihood ratio).
   This gives photocopy scale ratios and a ~1–2 block search window for each seam. We do **not** place sheets directly on `today.npz`: historic streets shifted and paper warps, so the prior only prevents periodic-grid and open-water jumps. If print-to-print overlapping streets strongly contradict a sheet's prior, that sheet's translation window is dropped automatically.

3. **Pairwise seam maps (`join.pair_at` → `join.select_anchored_evidence`)**
   Inside each seam's coarse window, we evaluate both overlapping interior streets (`lines`, phase correlation × street agreement) and abutting border edges (`frontier`, outer border + arriving perpendicular streets) and pick whichever signal is stronger for that seam.

4. **Global coarse placement (`join.solve_mixture`)**
   A two-phase mixture solver combines all pairwise shift maps into one rigid layout: Phase 1 downweights outlier seams, 2-D map consensus rescues any shifted sheet or block, and Phase 2 re-reads sub-pixel shifts from the match maps until everything settles.

5. **Full-resolution crossing fit (`join.match_crossings` → `join.solve_held`)**
   We lift the coarse layout back to full page resolution and run three rounds of mutual-nearest street-crossing matching and mixture-weighted least squares, refining every sheet's shift, rotation, and scale strictly from the historic print itself.

6. **Whole-year world placement (`join.place_group`)**
   We lift every sheet's crossings into the joined frame and fit **one** rigid citywide similarity onto `today.npz` (today's + retired crossings), initialized from Step 2's anchors. Composing that with each sheet's `M[sheet]` and `way_up` quarter-turn yields a `Similarity` (`scan page px -> EPSG:2227 ft`) for every sheet in `placement-<series>.json`.

7. **Coupled crossing-TPS warp (`warp.fit_series` → `warp.write_sheet` → `warp.place_series`)**
   Starting from Step 6's rigid similarities, each sheet keeps its own smooth mapping rather than pasting sheets into one giant raster:
   - Stage 0 (`_verify_and_unstretch_series`) runs a two-pass global bidirectional affine + neighbour-seam check over anisotropic scales (`±4%`) and multi-block shifts so periodic-grid local optima and scanner aspect stretch are resolved before local refinement.
   - A joint Huber-IRLS affine solve across all sheets (with world match radius capped below `0.48 * d_block` so parallel avenues cannot alias) aligns every sheet to `today.npz` and to its neighbours' overlap crossings.
   - One sparse linear solve (`scipy.sparse.linalg.splu`) fits a coupled discrete thin-plate spline residual grid (~3 blocks/cell) across all sheets simultaneously, minimizing exact discrete bending energy (`Dxx, Dyy, √2 Dxy`) with Tukey-weighted world ties (so moved/historic streets drop to weight 0) and strongly weighted seam ties.
   - Each sheet exports its affine as a 4-corner `SheetTransform` and its smooth TPS residual as a 50-px `Correction` grid (`correction.npz`), then warps `warped.tif` and `warped_paper.tif` directly to `data/warp/<series>/<sheet>/` on CPU via `sfzmaps.warp.warp_with_correction`.
