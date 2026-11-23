# What the `place/` code does: an audit from the code (2026-11-23)

Asked for by the owner ("YOU ARE GOING FROM YOUR FLAWED MEMORY. DO A PROPER CODE AUDIT"). Four readers went through
the code on branch `placement-one-process` line by line, checking every docstring against the code under it. The
claims marked **[checked]** were then re-read in the code by the session that wrote this note. The pipeline was not
run for this. Paths are under `pipeline/src/sfzmaps/`; `S` = `place/start.py`, `F` = `place/finefit.py`,
`M` = `place/measures.py`, `I` = `place/inputs.py`, `P` = `sheetwarp/probabilistic.py`, `T` = `sheetwarp/targets.py`,
`C` = `cli.py`.

## The findings that matter most

1. **The rough placement is voted by block numbers only.** Every pair of block-number reads gives one scale and
   rotation (`S:301-311`) **[checked]**. Street names take no part in the votes. A sheet with fewer than two matched
   block-number reads is "cannot place" (`S:871`) **[checked]**. Several 1921 sheets have none or few.
2. **A read that matches nothing is dropped,** not kept as a misread (`S:224-232`) **[checked]**; `inputs.py` says
   the opposite.
3. **A block number is matched against the whole city,** after padding or truncating to four digits; with no exact
   match, every block with those digits is merged into one shape, wherever they are (`I:379-402`,
   `sources/datasf.py:83-85`).
4. **"The lots of 1921" are not 1921 records.** A lot counts as existing in a year when `created <= year < dropped`
   (`districts/lots.py:94-96`) **[checked]**, and `created` is minus infinity unless a retired lot is found under it
   (`lots.py:47-60`) **[checked]**. The records reach back only to the late 1980s (per the docstring,
   `lots.py:10-11`). So for old maps "the year's lots" are modern lots with no recorded history, carrying modern block
   numbers. Every block line the fit aims at, and every "official" line in the pictures, comes from these.
5. **Today's placement reaches the results through the settings.** Every setting the rough placement uses (line
   spread, direction strength, read spreads and misread shares, ink-noise length) and the bend's stretch prior are
   measured by `place m0` under `data/warp`, today's published placement (`m0.py`, `measures.py:216-220`), which was
   fitted from the corner-matched control points. The docstrings saying "nothing from the old pipeline" (`F:15-16`,
   `C:1223`, `I:1-2`) are wrong.
6. **The score cannot see a grossly wrong placement.** A side counts as measured only when the printed edge it found
   is within one street width of today's face (`M:1015`) **[checked]**, so a measured offset can never exceed the
   street width. A badly placed sheet shows up only as fewer measured sides, which the headline numbers leave out;
   only `compare_cuts` counts them. A shift of one whole block re-measures the neighbouring street and scores well.
7. **The 1921 settings nonsense has a found cause in code.** `geyer_tau` can return a negative ink-noise length
   (`m0.py:163-174`) **[checked]**. The code then tests `if corr_ft` (`m0.py:1398`) **[checked]**, which is true for
   a negative number, so the weight on each block side goes negative, the printed / not-printed choice flips, and the
   line spread runs to about half of 255 px. The same happens to the direction strength (`m0.py:1476`). Nothing in
   that chain depends on block numbers. Why the length comes out negative on 1921 is not known (it needs the data:
   see `ink_noise_corr_len_straight_ft`, `noise_sd_px.interior`, `line_spread_px.temper`, `two_part_reference.sigma`
   in the M0 file).
8. **No duplicate list exists on this branch** (`inputs/<series>/duplicate_scans.csv` is read at `I:211-218`; no such
   file is checked in), so nothing stops both copies of 1921's Section 12 being placed and counted.
9. **`place start` loses its result if today's placement is missing:** `start.json` is written after the comparison
   with today (`C:1185-1203`).

## `sfzmaps place start`: the rough placement

In order (`S`, `C`):

1. Refuses a sheet listed as a duplicate (`C:1158-1162`). Loads the series' settings (`S:866`,
   `settings.py:65-105`); every setting must be present even though the start does not use `STRETCH_SPREAD` or
   `FIELD_*`.
2. Kept paper = what the frame cut left (`outside.png`, `I:200-203`).
3. Loads the reads from `labels.json` (`I:405-425`). A block-number read becomes the year's lots of that number
   merged into one shape; a street read becomes every centre line of that normalised name (exact string match;
   renamed streets are not handled). Unmatched reads, and reads off kept paper, are dropped.
4. Fewer than two block reads left: "cannot place".
5. Votes: every pair of block reads gives a scale and a rotation, from the distance and direction between the two
   printed labels against those between the two block centres. Votes go on a grid of scale by full circle of
   rotation; a peak is kept when at least two pairs sharing no read lie within their own spread of it; the three
   densest peaks go on (`S:314-365`).
6. Each peak is refined on all reads (block and street) by EM with a misread share (`S:459-479`), then sampled
   (3000 + 6000 Metropolis steps, seed 0) for a mean and covariance (`S:430-456`).
7. Printed lines: 32 scale/rotation candidates are drawn; today's block-edge points are laid along the year's block
   outlines; the page's ink is split from paper by a two-group fit, thinned to centre lines, weighted by the chance
   of being thin, and binned by direction; for each candidate an FFT correlation of block edges against ink, plus the
   reads' term, gives the best shift; the best candidate is polished (`S:740-853`).
8. Up to 8 passes while the winner falls outside the cloud of candidates or a finer grid is allowed (`S:921-933`).
9. Results sorted by log posterior; near-duplicates dropped (`S:939-953`).
10. The command then compares with today's placement and draws a picture (`C:1184-1203`).

Reads: `data/place/m0/<series>.json`; `data/frame/.../outside.png`, `erased.png`; `data/work/.../page.png` (size
only); `data/work/.../labels.json` (the paid reader's saved answers); `data/ref/streets.parquet`, `parcels.parquet`,
the lot-lives cache; `inputs/<series>/duplicate_scans.csv`. Not read: `transform.json`, `blocks_px.geojson`,
`rough.json`, `refine.json`, `page.json`. The command's report reads `data/warp/.../transform.json`.

Writes: `data/place/<series>/<sheet>/start.json`, `start.png`.

Picked numbers (all tagged "engineering", none from a measured file, `S:61-78`): 3 peaks, 32 candidates, 8 passes,
3000/6000 sampler steps, seed 0, vote bin a quarter of the median spread, a 4-sd reach, step sizes as fractions of
the blur. The misread density uses the page diagonal computed in place although its comment cites M0 (`S:250-254`).

Fragile: the three peaks are compared by log posterior although each was computed with its own blur and grid
(`S:939`); the FFT shift grid wraps around unpadded (`S:544`); one random generator serves every peak, so later
peaks' draws depend on earlier ones (`S:886`); a zero direction strength divides by zero (`S:522-552`); one
series-wide line spread in pixels is used for every sheet whatever its scan resolution (`S:775`).

## `sfzmaps place fine`: the bend

In order (`F`, `P`, `T`):

1. Reads the best start from `start.json`. Uses the frame-cut page; ink is gray below 128 on kept paper
   (`F:152-162`).
2. Takes the year's lots the start puts on the page, merged into blocks; keeps their edges inside kept paper less the
   Presidio; a point every 2 ft with a direction (`T:56-81`, `F:103-134, 206-253`).
3. On the scan: each ink stroke's centre line, half width and direction. A two-group width fit over the page's ink
   gives the thin-line cut and a thin chance per pixel (`F:183-200`, `P:133-149`). For each of 18 directions, a map
   of the distance to the nearest thin centre line (capped at 255 px).
4. Street width: from today's lots and centre lines (`F:216-239`).
5. Moves a grid of corrections (a node every 50 px, starting at zero). The loss: each point is either on a blurred
   thin line running its way or "not printed"; a pull of the grid toward zero; a stretch term held to M0's value; a
   fold penalty. The blur starts at half a street width and halves each stage; after each stage the line spread and
   the not-printed share are re-estimated (`P:244-324`). Up to 800 steps a stage.

Differs from `sfzmaps warp` on main in: the starting placement (the start, not `data/work/transform.json`); no
control points; street width from lots, not from traced blocks; thin-line cut from the page's stroke widths, not
from traced block outlines; the area from the frame cut, not the old footprint; the stretch prior pooled over the
series from M0, not measured per sheet; no "first correction" and no choice between corrections; no special fit for
2000 p09/p10; writes no warped image. Each could change the result.

Reads: the frame cut; `page.png` (size only); `start.json`; the M0 file (only the stretch prior is used); DataSF
lots and streets. Does not read anything the corner tracer or corner matching wrote, directly. Writes
`data/place/<series>/<sheet>/fine/correction.npz` and `placement.json`.

The change to `probabilistic.py`: with no control points it skips their term, their EM and one log line; with
control points the same expressions run as before.

Assumes: the year's block edges are printed as thin strokes; anything thin is a target, text and thin hatching
included; thick zoning lines are left out of the distance maps; blocks printed but absent from the lots give no
points but their lines can still attract points; the start is already within about half a street width.

Fragile: beyond the fitted grid the correction is zero when applied but held at its edge value during the fit, so
the result jumps at the crop's edge (`transform.py:104`); the inverse is the best of 60 damped steps with no failure
flag (`F:278-292`); mps and cpu give different bits.

## The score, the report and the pictures (`M`, `place/report.py`, `place/look.py`)

**The street-cut score.** Stations every 10 ft along each of today's street segments. At each, a cut across the
street; today's face is where the cut enters the year's block. Ink along the cut is turned into strokes (a two-group
fit of gray levels, cut at 0.5). The printed street is the pair of strokes whose span overlaps today's street most.
A side is "not printed" when the chosen edge is nearer the street's middle than its face, or farther from the face
than the street's width; "not observed" when the cut leaves kept paper. One number per side of each segment (the
median over stations); per sheet the median, 90% point and maximum over measured sides, with intervals.

What it can and cannot see: a side drops out once the placement is off by more than a quarter of the street's width
on the side the print moved toward, and either side once off by the full width. Gross errors appear only as fewer
measured sides. A thick zoning line along a block line shifts the stroke's middle; a missing block line lets
hatching or lettering be picked; a street whose width changed since the map offsets both sides.

**Other measures.** `compare_cuts` (a candidate on the reference's measured sides, dropouts as worst);
`reads_in_blocks` (assumes a printed block number is the year's block number); `distance_ft` and the printed/blank
split; `bend_ft` (how much the placement curves straight fitted lines: a similarity scores zero whatever its
accuracy); `placement_vs_marks` and `marks_check` (against the hand-marked crossings). `fit_to_print`,
`print_to_lines` are debugging aids only. `overlap_windows` is dead code.

**The report** also reads `data/work/.../blocks_px.geojson` (through `Sheet.block_line_half_width`, to report today's
thin-line cut), `data/warp` and `data/work` placements, and baseline files with no freshness check.

**Pictures.** `street_offsets`: one colour per side, drawn 3 px wide along today's face at whole-pixel rounding (it
makes straight lines look wavy); colours clip at 20 ft; gross errors are grey, not red. `overlay`: 1 px lines; later
placements cover earlier ones. `warp_onto_map` / `warped_scan`: the resampling direction is right and the official
lines are not moved; the reduced `_whole.jpg` fades the 1 px red lines almost away.

## Inputs and the settings measurement (`I`, `place/m0.py`)

- `sheets` keeps only sheets that already have today's placement in `data/warp`.
- `series_year` gives 1921 for "1921", 2000 for "2000-digital-*", and today's lots for unknown names.
- Face points go to their nearest centre line with no distance limit (`I:327-330`).
- `place m0` measures, all under today's placement after the sheet warp: the correction spectrum (feeds `FIELD_*`,
  which no code reads); the stretch spread; the ink-noise correlation length; the line spread; the read spreads and
  misread shares (the spread from street reads only); the direction strength.
- The build change: `place/` is left out of the build stages' code dependencies; DVC may show those stages as
  changed until rebuilt (not checked).

## Docstrings that disagree with the code

`F:15-16`, `C:1223`, `I:1-2` ("nothing from the old pipeline / an earlier placement"); `I:11-12, 345, 408`
(unmatched reads "kept"); the start's module text (one "cannot place" reason, "the densest" shift, eps held in the
polish); `M:7` ("one side set fixed for every placement"); `M:25` ("writes only data/place"); `P`, `T` comments
saying "today's placement" where this path uses the start; `m0.py:15-16`; `I:380` ("four digits"); the report's
"differs only in having no control points".

## Not determined

Whether BLAS threads change the start's results; whether a NaN from `to_page` breaks `cv2.remap`; duplicate
(segment, side) pairs in `compare_cuts`; why 1921's ink-noise length is negative; whether today's 1921 placement
itself rests on block numbers matched to modern blocks (`anchors.py:87`).
