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

1. **Relative rotations & print scales (`join.sheet_turn` → `join.solve_turns`)**
   Each sheet is oriented north-up and downsampled so streets are ~3 working pixels wide (giving mixed-DPI scans their own grid size). For each pair in `pipeline/inputs/sheet_neighbours.csv`, we correlate faded 2-D log-polar Fourier magnitude spectra to measure relative rotation and print-to-print working-grid scale ratio (switching off unit scale only when a scale-shifted row beats unit scale by ≥1.25× on mixed-DPI scans), then run a robust mixture solve across the whole graph so bad seams drop out.

2. **Coarse street-grid prior (`join.anchor_series`)**
   We match each sheet's street crossings against the modern street grid (`today.npz`) via a Gaussian distance field and a two-tier similarity ICP search (global citywide basins plus local ±1–2 block lattice refinement) ranked by bidirectional F1-weighted GLRT evidence so sparse/coastal sheets cannot slide onto denser interior grids. All scales and acceptance thresholds are measured from `today.npz` itself. Unanchored sheets inherit print-to-print scale ratios from Step 1 via `anchor_rs`. If print-to-print overlapping streets contradict a sheet's prior—either unmistakably on one edge or via ≥2 neighbours agreeing on the same shift vector—that sheet's prior window is dropped automatically.

3. **Pairwise seam maps (`join.pair_at` → `join.select_anchored_evidence`)**
   Evidence selection runs independently per connected group (so abutting zoning layers never force `frontier` onto overlapping height layers). Inside each seam's coarse window (wide `1–2 * d_block` for 2-D `lines`, halved for 1-D `frontier`), we pick whichever signal is stronger for that seam.

4. **Global coarse placement (`join.solve_mixture`)**
   A two-phase mixture solver combines all pairwise shift maps into one rigid layout: Phase 1 downweights outlier seams, 2-D map consensus rescues any shifted sheet or block (preserving already-inlier windowed edges), and Phase 2 re-reads sub-pixel shifts from the match maps until everything settles.

5. **Full-resolution crossing fit (`join.match_crossings` → `join.solve_held`)**
   We lift the coarse layout back to full page resolution and run three rounds of mutual-nearest street-crossing matching (with an alley-collapse radius floor of `0.45 * d_block`) and mixture-weighted least squares on overlapping `lines` edges—solving per crossing-connected component and re-attaching across Step-4 bridge seams rather than aborting a whole group over one sparse or abutting seam.

6. **Whole-year world placement (`join.place_group`)**
   We lift every sheet's crossings into the joined frame, fit **one** citywide rigid similarity onto `today.npz`, and refine **one** global bounded 6-DOF affine on the whole stitched mosaic to absorb linear citywide bow safely. Composing that with each sheet's `M[sheet]` and `way_up` quarter-turn writes per-sheet `Similarity` and `affine_ft` into `placement-<series>.json`.

7. **Coupled crossing-TPS warp (`warp.fit_series` → `warp.write_sheet` → `warp.place_series`)**
   Starting from Step 6's whole-mosaic affines, each sheet keeps its own smooth mapping rather than pasting sheets into one giant raster:
   - Any dense sheet (`≥ 40` crossings) with initial misfit > `0.18 * d_block` runs a bounded local chamfer FFT over small X/Y aspect scales (±6% / ±4%), guarded by bidirectional F1 so sparse/coastal sheets stay strictly locked to their stitched mosaic.
   - A joint Huber-IRLS affine solve across all sheets (world match radius capped below `0.48 * d_block` so parallel avenues cannot alias) aligns every sheet to `today.npz` and to its neighbours' overlap crossings, with stitched-mosaic virtual border ties keeping abutting/sparse seams (`< 5` crossing ties) continuous.
   - One sparse linear solve (`scipy.sparse.linalg.splu`) fits a coupled discrete thin-plate spline residual grid (~3 blocks/cell) across all sheets simultaneously, minimizing exact discrete bending energy (`Dxx, Dyy, √2 Dxy`) with Tukey-weighted world ties (so moved/historic streets drop to weight 0) and strongly weighted seam + virtual border ties.
   - Each sheet exports its affine as a 4-corner `SheetTransform` and its smooth TPS residual as a 50-px `Correction` grid (`correction.npz`), then warps `warped.tif` and `warped_paper.tif` directly to `data/warp/<series>/<sheet>/` on CPU via `sfzmaps.warp.warp_with_correction`.
