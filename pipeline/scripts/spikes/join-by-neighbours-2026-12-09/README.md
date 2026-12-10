# Join a year's sheets by their neighbours (trial, December 2026)

A trial, not part of `sfzmaps build`. It joins the scanned zoning-map sheets of one year to each other, print to
print, before anything is placed on the street map.

## Why

The placement on this branch starts every sheet from a hand-drawn latitude/longitude box and then fits each sheet on
its own. The owner rejected that: a sheet's place depends on its neighbours' places, and the sheets themselves say
which sheet lies on which side. The process he asked for:

1. frame cut (`sfzmaps frame`), street finder (`streets-<S>` stages): as they are;
2. **join** a year's sheets to each other from a hand table of neighbours (this trial);
3. place the joined year once on the street map, today's streets plus the retired ones (not started);
4. one warp in which the sheets stay separate sheets that move together (not started; today's `whole.fit_whole`
   warps one merged picture);
5. publish.

## Run it

    cd pipeline
    pixi run uv run python scripts/spikes/join-by-neighbours-2026-12-09/run_nosweep.py run series=1968
    pixi run uv run python scripts/spikes/join-by-neighbours-2026-12-09/run_nosweep.py run series=1980

About 35–65 seconds and 2 GB a year, CPU only, no paid calls. Overlapping vs. abutting evidence is detected
automatically (`evidence=auto`, the default; pass `evidence=lines` or `evidence=frontier` only to override). It needs
the year's frame cuts and street finder outputs (`data/frame`, `data/streets/<S>/<sheet>.npz`; stages `frame` and
`streets-<S>`), and reads `inputs/sheet_neighbours.csv` (series, sheet, side, neighbour: read by eye from each sheet's
"SEE SHEET n" or "Join Sec. n" notes; 1980 from sheet 1's index; 1948's sheets state only 8|9 and 9|11).

It writes `data/place/join-trial/<S>/final/`: `seams-<S>.jpg` (each sheet's extracted streets, neighbours in two
colours, white where they coincide), `mosaic-<S>.jpg` (the scans), `run.log`'s content on stdout, and
`pairs-`, `mixture-`, `loops-`, `sheets-<S>.csv`.

## What it does

Files: `run_nosweep.py` (entry), `join.py` (Fourier steps, match maps), `mixture.py` (two-phase weighted solve + 2-D
map consensus), `run_year.py` (loading, per-sheet working scales, street pictures, output pictures), `s2_year.py`
(mixture-weighted crossing fit).

1. **Rotation at unit working scale.** Each sheet is scaled to a common working grid (`run_year.working_scales`,
   scaling `d_s` by north-up page height so mixed-DPI scans such as 1921 sheet 12 match the rest of the year). Per
   neighbour pair, one log-polar Fourier magnitude comparison (`join.sheet_turn`) of the two sheets' street pictures
   faded from each joining side (`FADE = 0.5`) measures relative rotation at unit working scale (`r = 1.0`, never
   fitting a free scale across disjoint neighbourhoods) inside `|turn| <= TURN_MAX_DEG` (60 deg, excluding +-90 deg
   grid-symmetry aliases while keeping diagonal section 8 at ~45–55 deg). Each group's rotations are solved in two
   phases (`solve_turns`): heteroscedastic curvature-weighted Gaussian + uniform(120 deg) mixture EM on top peaks
   (weighting each pair by its ±2 deg peak curvature so broad curvy-hill spectra like 1980 `6-12` cannot outvote sharp
   grid seams), then anchored-neighbour vectorized 1-D log-lift consensus over the already-computed FFT correlation
   curves (`C[0]`, resolving unanchored outlier sheets against anchored neighbours first), local-peak re-read, and a
   second curvature-weighted EM solve. `s_rot` is the settled EM spread (floored at `D_THETA / 2`).
2. **Match map (auto-detected evidence).** `run_nosweep.py` evaluates both `lines` (2-D overlapping street interiors:
   phase correlation x street-ink agreement x `depth_weight`, `clip(1 - t, 0, 1)` along the joining side's normal with
   no along-side breadth penalty) and `frontier` (two-channel abutting outer street frontiers extracted by axis-aligned
   `cumsum` in `join.frontier_pics` — outer street frontier `F` plus zero-mean inward-arriving perpendicular-street
   density `T` over `stub_len = 4 * margin` to break straight-seam translation plateaus — matched by unit-norm FFT
   cross-correlation in `join.frontier_surface`, with no phase whitening or empty-frame denominator dilution), and picks
   whichever has the higher median top-peak street-ink agreement (`lines` wins 0.55–0.65 vs 0.18–0.28 on all overlapping
   years; `frontier` wins 0.397 vs 0.301 on 1980). Both enforce `join.half_plane` (B's kept centre beyond A's on
   `side_a`) and keep the float32 match map in memory for Step 3.
3. **Placing.** Per connected group (`mixture.choose`): Phase 1 Gaussian + uniform(`A_w`) mixture EM on top peaks using
   distinctness-weighted priors `q_p1 = q_e * max((T_e - R_e) / T_e, 1e-3)` and Rayleigh-median initial spread so empty
   seams (`8-9`) and tied periodic aliases (`5-13`, `3-6`) drop to `w ~ 0` without outvoting unambiguous seams; 2-D
   dilated excess-score map consensus (`_consensus_2d`, using width-invariant elliptical max-dilation with an anchored
   strong-support guard so broad outlier bumps cannot displace sharp real peaks) for any sheet touching a Phase 1
   outlier; Phase 2 alternating strong-peak-gated 2-D match-map re-read (`min_score = max(0.5 * top, mean_s)` inside
   `_reread_from_map`, E-step before M-step, spread floored at `peak_r^2`) and weighted least squares using full
   scale-invariant peak-strength priors `sc / (sc + median(T))` (never penalising sharp periodic street grids once
   re-read) until settled.
4. **Crossing fit.** Three rounds (`ROUNDS = 3`) of mutual-nearest street-crossing matching within `R` (half the
   seam's shortest street repeat, `s2_year.match_crossings`) and iterative mixture-weighted least squares
   (`s2_year.solve_held`), where each crossing's weight is its Gaussian-inlier vs uniform-on-disc(`pi R_e^2`)
   responsibility (zero hand-picked robust cutoff). Step 3 outliers (`w < 0.5`) are excluded from round 0, and
   `s_size` is measured per group from round-0 crossing scale residuals (MAD x 1.4826, floored at `fingerprint.D_RHO`).

## State

Judged by eye on the `seams-<S>.jpg` (and `mosaic-1980.jpg`) pictures generated from the same command (`evidence=auto`).

- **1960, 1964, 1968, 1972, 1975** (overlapping sheets, auto `lines`): all 13 sheets cleanly aligned across all 19/19
  seams in every year (`sigma_c = 4.86–5.49` page px; all previously loose seams on 1968 and 1972 are tight).
- **1980** (abutting sheets, auto `frontier`): all 13 sheets cleanly aligned (`sigma_c = 9.91` page px; 18/18 land
  seams matched, water-only `8-9` cleanly ignored). All three earlier faults (sheet 12, `4-5`/`5-6` slip, `9-10`) and
  the 1-block east slip on `5-13` / sheet 13 are resolved (`5-13`: 31 crossings at 3.4 px / `-0.012` deg; `6-12`:
  `+0.093` deg; `11-12`: 5.7 / 9.2 px).
- **1921, 1929, 1935** (early overlapping atlases with diagonal section 8, auto `lines`): all joined sheets cleanly
  aligned — 1921 all 14 sheets (including 1.7x-DPI sheet 12 and diagonal sheet 8, `sigma_c = 8.94` px), 1929 all 10
  joined sheets (15/15 seams, `sigma_c = 7.74` px), 1935 all 14 sheets (22/22 seams, `sigma_c = 5.52` px).
- **1948**: only 3 sheets (8, 9, 11; 2 pairs) are in `sheet_neighbours.csv` so far (`9-11` matches 204 crossings at
  3.5 px; `8-9` has no loop yet to disambiguate its diagonal corner overlap until the rest of 1948 is tabled).

## The owner's rules for this work

- No loop over candidate values of any parameter (angles, sizes, depths, shifts, candidates tried one by one). Only
  all-at-once forms: one FFT over every shift, running sums, vectorized array consensus, linear/EM solves.
- No hand-picked numbers. Remaining structural/numerical definitions: `STREET_PX = 3`, `TURN_MAX_DEG = 60` (strictly
  inside a 90 deg quarter turn while keeping diagonal sections), `D_THETA`, `D_RHO`, `±2 deg` finite-difference peak
  curvature span in `solve_turns`, `stub_len = 4 * margin` inward-stub band in `frontier_pics`, `LOW_CELLS = 4`,
  `MIN_MATCHES = 3`, `ROUNDS = 3`, `±10%` same-DPI page-height band in `working_scales`, the `0.5 * top_score`
  off-top re-read gate in `mixture.solve`, and float64 round-off floors (`1e-9`, `1e-6` curvature floor, `1e-3`
  Phase-1 distinctness floor). `FADE = 0.5` is the owner's.
- One change at a time, run on real years, the whole-map picture shown each time. A result he called good is not a
  reference to measure later runs against.
- Tried and dropped, with the reason: frame tilt as the rotation (drawings sit turned 2 to 6 degrees inside their
  frames); free +-5% Fourier scale search (`SIZE_SPAN`, fit neighbourhood block spacing instead of scan scale);
  along-side breadth penalty in `breadth_depth` (penalised staggered neighbours); `q = 1 - runner-up/top` as the final
  Phase-2 prior (penalised sharp periodic grids; Phase 1 uses bounded distinctness only for initial outlier rejection
  before Phase 2 restores pure strength prior); an affine fit per sheet (absorbed matching errors); thin one-pixel centre lines
  (ties); a whole-maps-together step after the solve (made 1968 and 1972 worse); rotation and size frozen exactly
  (left seams 20 to 40 px apart).
