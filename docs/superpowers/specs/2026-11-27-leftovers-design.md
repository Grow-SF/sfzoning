# Sheets-agree leftovers: every review finding, the "different today" crossings, the Glen Park crop (short design)

Date: 2026-11-27. Branch `placement-one-process` (local). Spike folder
`pipeline/scripts/spikes/street-fingerprint-2026-11-27/`; results under `pipeline/data/place/street-fingerprint/`.
Recon scripts (throwaway, $0): `pipeline/data/place/street-fingerprint/plan-scratch/p1..p12_*.py`.
Builds on `docs/superpowers/specs/2026-11-27-sheets-agree-design.md`.

## Intent

The sheets-agree spike was built and reviewed on 2026-11-27, and the reviewers' small findings were left undone.
Owner: "Literally never do this. There's no reason to ever leave things undone." This batch does all of them, shows
the owner what the 36 "different today" seam crossings are (his answer to "do they need a rule?" was "will need to
see what you mean"), and finds the pair of sheets behind his Glen Park crop, as promised.

Goals: every finding below done, each with its own check; two sets of pictures with plain numbers; nothing in the
1921 placements or record moves except the two fields this batch adds. Non-goals: no new rule for "different today"
ties, no new method for the Glen Park spot, no change to `pipeline/src/` or `pipeline/inputs/`. Anti-goal: a
"cleanup" that quietly changes a placement, a picture or a number already reported.

## Part A: the findings

From the reviews (all twelve):

1. `agree_series.py` reads `sys.argv[1]` as the series, so `--no-write 1921` takes `--no-write` as the series.
2. `agree_series.py`: the `by_kind` dict comprehension binds a mask with `for m in [np.array(...)]`.
3. `stitch.py`: `--kinds` or `--tag` as the last argument raises `IndexError`.
4. `seam_look.py`: an empty crop (box outside the picture, or no area) fails with `ZeroDivisionError`.
5. `seam_look.py`: the tags pick the stitched pictures, but the crossings come from fixed folders (`placed_tiled`,
   `placed_agree`), so other tags would show crossings that do not match the picture.
6. `seams.spread_at` raises numpy's empty-array `ValueError` for a sheet with no control points.
7. `agree.py` reaches `shapely.geometry.shape` through `import shapely` alone.
8. `agree.kept_outline` and `agree.footprint` have no test; a sign slip in the y flip would mirror every footprint.
9. Lines over 120 characters in `stitch.py` and in `seams.py`'s docstring.
10. `agree_series.py` removes the old output folders and then writes; an interruption leaves a partial set that
    `stitch.py` would read.
11. The guard in `agree._log_scale_fit` (series share pi not strictly between 0 and 1) has no test.
12. The sheets-agree spec cites a coarse-grid warp error ("within 0.078 page px") that no file records.

Found in my own pass over the spike (each marked "mine" in the plan):

- A1. More lines over 120 characters: `agree.py` (2), `seam_look.py` (1), `test_fingerprint.py` (1), `place_fp.py`
  (2), `run_series.py` (2), `sheetdata.py` (1).
- A2. `agree.kept_outline` of a page whose frame cut keeps nothing returns an empty geometry, and the failure comes
  later as numpy's "zero-size array" in `short_side_px`.
- A3. `agree._log_scale_fit` with a ground G that is not finite: infinity fails as "math domain error", NaN reaches
  the pi guard with a message about the share, not about the bad G.
- A4. `stitch.py` on a series with no placed sheet fails in `np.vstack` ("need at least one array").
- A5. `stitch.py`: no SERIES gives `IndexError`, a word in the FT_PER_PX place gives a float `ValueError`.
- A6. `seam_look.py`: fewer than three arguments gives a `TypeError`, and the usage text does not offer the tags.
- A7. `tiling.py`: no SERIES gives `IndexError`; with a SHEET it lists the candidates of one step 1 candidate unless
  `FP_CANDIDATES=3` is set, while the picks it is compared with were made from three (its docstring says "every
  candidate the placement fitted"); a sheet without today's placement fails reading `data/warp` for a check-only
  number; a series with one placed sheet fails in `np.vstack`.
- A8. `place_fp.py` / `place_city.py`: an option as the last argument raises `StopIteration` (same fault as item 3).
- A9. `districts.py`: no argument raises `IndexError`, and any word other than `set` / `apply` runs `check`, while
  the docstring offers `check`.
- A10. `stitch.py`'s docstring says "Two pictures"; it writes three and a sidecar.

**Item 11, decided by measurement** (`plan-scratch/p10_pi_guard.py`, `p11_pi_one.py`). The guard is reachable
with finite input, so it gets a real test. 20,000 adversarial random series found one case: three sheets, two of
whose picks have the same G to the last bit. The third sheet then has no scale evidence (its others' spread is 0),
but its far candidate still sets the range of the uniform part. Every remaining candidate sits at the series' G, so
EM gives the uniform part no share: pi = 1.0 exactly. The smallest form: A and C at G, B at G + 1e-6 (in log) with a
second candidate at G - 3; refused for every gap tried from 6.8e-13 to 1e-6. NaN reaches the guard too, which is
why A3 adds a clear finite check before it. **My call:** keep the refusal (two sheets with bit-identical ground
means the same input twice, like a duplicate scan) and make its message say so. The simpler option beside it:
treat pi = 1 as "no scale evidence" (every weight 1). 1921 never reaches it (pi = 0.29).

**Item 10, my design.** Each output folder is written whole beside the old one (`<name>/.<series>.new`), then
swapped in by two renames, and the record is written to a `.tmp` file renamed last. An interruption while writing
leaves the old set whole; the only gap is the instant between the two renames of one folder.

**Item 5, my design.** Each panel takes each sheet's crossings from the folder its own picture was drawn from (the
stitched sidecar's `kinds`), so the marks always match the picture, whatever the tags.

## Part B: what the 36 "different today" crossings are (recon, `plan-scratch/p1`, `p7`, `p8`)

A "different today" tie is a printed crossing that two neighbouring sheets both drew, and that each sheet matched to
a different crossing of today's map. Measured on 1921 (record `agree/1921_agree.json`; each sheet's matches read
back from its `placed_tiled` control points):

- **Never a block off.** The two crossings of today's map are 31.5-271.2 ft apart, median 77.5 ft. In 34 of 36 they
  the second is the first one's nearest crossing on today's map. The two sheets' own marks of the printed crossing are
  only 2.6-106.4 ft apart before the seam step (median 22.9), 21.0 median after: the sheets agree with each other on
  where the crossing is printed; they disagree only on which of two close crossings of today's map it is.
- **Three kinds, by the street names at today's two crossings** (`streets.parquet`, active rows; every crossing lies
  on its streets to within 1e-9 ft):
  - **same streets, 6**: one pair of streets meets twice within 31-76 ft, e.g. Monterey Blvd's two carriageways at
    Detroit St (31.5 ft); Van Ness Ave meets Willow St twice (42.5 ft) and Austin St twice (60 ft); 30th St meets
    Sanchez and Laidley twice each; Randall meets Whitney twice. The print draws one crossing; today's map has two.
  - **shares a street, 27**: two neighbouring crossings along one street, 40-158 ft apart, e.g. Mission St at Rolph
    vs Niagara (77 ft), Van Ness Ave at Myrtle vs Alice B Toklas Pl (42 ft), Market St at Drumm vs Main (82 ft). One
    sheet's match is probably the wrong neighbour, or the cross street moved or was added since 1921.
  - **no street shared, 3**: two different places: freeway ramps at Alemany / San Bruno (44 ft), I-280 at Elmira /
    Helena (127 ft), and Diamond Heights (271 ft: Del Vale / Encline vs Marietta / Reposa), where the 1921 grid is
    gone and neither match is the printed crossing.
- **Where:** 10 on 094317284 / 094333266 (Bayview and the Bayshore industrial streets); 5 on 094219795 / 094348509
  (West Portal, Miraloma, Diamond Heights); 4 each on 094142210 / 094149543 (Van Ness), 094348509 / 100525362
  (Mission St), 094254223 / 100525362 (Noe / Bernal); 9 more spread over 7 pairs. One printed crossing (094219795's
  crossing 539, Teresita Blvd at Foerster) is in two ties.
- Neither sheet adds a control point at these ties; each keeps its own step 3 match there, so in the "shares a
  street" and "no street shared" kinds one sheet (at least) carries a control point on the wrong crossing.

**The pictures** (my design; no rule is added):
- An overview: the small stitched 1921 picture with each tie as a bold numbered dot, coloured by kind.
- One sheet per kind ("same streets", "shares a street", "no street shared"). Each tie is two panels side by side:
  sheet A warped alone onto today's map, then sheet B; today's street centre lines bright cyan 3 px; a ring 4 px
  wide around each of today's two crossings (orange = A's match, blue = B's); the sheet's own printed crossing as a
  filled dot in its colour. Each panel is 600 ft square, warped at the finer sheet's own ft per px and shown
  enlarged 4 times, pixel for pixel (display only). A caption names the streets and gives the two distances.
- The numbers: a table per tie, and the summary above, from the script.

## Part C: the pair behind the owner's Glen Park crop (recon, `plan-scratch/p2`-`p6`)

- **The spot:** the old 1921 street grid north of Monterey Blvd between Mount Davidson and Glen Park (numbered
  streets, Glen Ave diagonal, the circled "SECTION 13"), about x 5,996,900-6,000,100, y 2,095,900-2,100,100 ft
  (EPSG:2227). Today's map has nothing of it (Diamond Heights was rebuilt).
- **The pair:** 1921/20180102094219795 (north sheet) with 1921/20180102094348509 (south sheet; the circled
  "SECTION 13" is printed on it). They overlap in a band 3,650 ft tall right across the grid (28.6 million sq ft).
  Two more sheets reach the grid's east edge: 1921/20180102094254223 (its kept area starts at x 5,999,740) and
  Section 12, 1921/20180102100525362. The 094348509 / 100525362 pair drawn earlier lies further south-east, which
  is why that picture did not explain the crop.
- **What is doubled, and how far apart:** both sheets print the whole grid, and today's map has no crossing there,
  so each is placed across it only by bending from control points outside it. Before the seam step (the same
  placement as step 3 for all four sheets: their `placed/` and `placed_tiled/` files are byte-identical) their
  shared crossings in the box are 39.4 ft apart median (23 "neither" ties, up to 67 ft); along the grid's last
  street, 12-53 ft; the Glen Ave diagonal shows as two crossed lines. After: 14.8 ft median, last street 3-35 ft.
- **The grid's east edge line is not reached by the seam step.** Neither sheet has a single crossing on that line
  (0 crossings on each between x 5,999,900 and 6,000,150; the streets end there), so no tie can hold it. Their
  copies of the line are -14 to +21 ft apart before and +3 to +18 ft after, band by band (094348509 minus
  094219795; a slight relative turn). 094254223 prints a street there instead (edges at about x 6,000,002 and
  6,000,068) and shares no crossing with 094348509 at all. In the darker-wins stitched picture these give two to
  four parallel lines within about 70 ft along the grid's east side.
- This is a finding, not a fix: a printed line with no crossing on it gets no tie under the current method.

**The picture** (my design): one full-size picture of the box x 5,996,500-6,001,000, y 2,095,500-2,100,500 at the
finest covering sheet's own ft per px, 2 x 2 panels: rows before / after; left the darker-wins composite as the
stitched picture draws it (today's block lines red, 3 px); right each sheet's ink in its own colour (where two
sheets' ink coincides the colours multiply to dark; where they do not, the line shows twice in two colours), each
sheet's kept-area edge 3 px in its colour, and every shared crossing in the box as two dots (one per sheet) joined
by a black line. Plus the measured numbers and the seam picture of the pair (`seam_look.py`).

## Outputs

- Code (committed): fixes in `agree.py`, `seams.py`, `seam_look.py`, `agree_series.py`, `stitch.py`, `tiling.py`,
  `place_fp.py`, `place_city.py`, `districts.py`, `run_series.py`, `sheetdata.py`; new `rerun_check.py`,
  `warpbox.py`, `diff_today.py`, `spot_look.py`; tests in `test_fingerprint.py`.
- Record: each tie in `agree/<series>_agree.json` gains `today_a` / `today_b` (the index into today's crossings each
  sheet matched, or null); each stitched sidecar gains `grid_error_px`. Nothing else in either changes.
- Pictures and numbers (not committed): `agree/1921_different_today_*.jpg` and `.json`, `agree/1921_spot_glen_park.jpg`
  and `.json`, `agree/1921_seam_20180102094219795_20180102094348509.jpg`.

## Questions only the owner can answer

1. **Is this your spot?** I cannot see your crop. I found the old grid with the circled "SECTION 13" between Mount
   Davidson and Glen Park. Were the doubled lines you meant the grid's east edge line (three sheets, no crossings,
   untouched by the seam step), or the last street and the Glen Ave diagonal one block in (doubled before, pulled
   together by the seam step)? The Part C picture shows both.
2. **Which print is right at the grid's east edge?** 094219795 and 094348509 draw a single line there with the grid
   to the west (094348509 hatches the land east of it with no streets); 094254223 draws a street there with blocks
   to the east and hatched land to the west. Whether 094254223's west street edge is the same printed line as the
   other two decides whether the sheets disagree there by about 9 ft or by 23-32 ft. This is a reading of the maps,
   so it is yours.
3. After the Part B pictures: does any of the three kinds need a rule? (Your earlier answer was "will need to see
   what you mean"; nothing is decided here.)

## Results

Run on 2026-11-27 at commit 91d00c0, cost $0. Paths in this section are under `pipeline/` (`S` =
`scripts/spikes/street-fingerprint-2026-11-27`, `D` = `data/place/street-fingerprint`); pictures are under `D/`.
Tests named below are in `S/test_fingerprint.py`. Each command check below was run by the task that made the
change (its report is in `.superpowers/sdd/2026-11-27-leftovers/`); the `awk` line check and `tiling.py
nosuchseries` were run in the last task.

### Part A: every finding done, and the check that shows it

1. `agree_series.py` series argument: done. `PY S/agree_series.py` stops with "the following arguments are
   required: series" (exit 2); `PY S/agree_series.py --no-write 1921` ran on 1921 and printed the same run as
   before, less the old "cleared ..." lines (`diff` of the two printouts).
2. `by_kind` mask: done (a plain loop). The 1921 rerun is byte-identical (Steps 2 and 5 below).
3. `stitch.py` option as the last argument: done. `PY S/stitch.py 1921 --tag` prints "argument --tag: expected one
   argument" (exit 2).
4. `seam_look.py` empty crop: done. `test_seam_picture_refuses_a_box_outside_the_picture_or_without_area`.
5. `seam_look.py` crossings follow the pictures' tags: done. `PY S/seam_look.py 1921 20180102094348509
   20180102100525362 --before-tag step3` prints "BEFORE (1921_stitched_step3): ... from placed, ... from placed";
   `test_seam_picture_refuses_a_stitched_picture_drawn_without_one_of_the_sheets`.
6. `seams.spread_at` with no control points: done. `test_a_sheet_without_control_points_has_no_spread`.
7. `import shapely.geometry`: done (`agree.py` line 21). `test_kept_area_lands_on_the_map_the_right_way_up` runs
   through it.
8. Footprint test: done. `test_kept_area_lands_on_the_map_the_right_way_up`.
9. Lines over 120 characters in `stitch.py` and `seams.py`: done. `awk 'length > 120 {print FILENAME":"FNR}'
   S/*.py` prints nothing.
10. `agree_series.py` writes a run whole: done. `test_writing_a_series_swaps_in_the_whole_new_set`,
    `test_an_interrupted_write_leaves_the_old_set_whole`.
11. The scale-fit guard at a share of exactly 1: done (kept as a refusal, see "Calls made along the way").
    `test_scale_fit_refuses_a_series_share_of_exactly_one`.
12. The 0.078 sentence: done. Each stitched sidecar now records `grid_error_px`
    (`test_the_coarse_grid_error_is_kept_and_printed_with_or_without_samples`), and the sheets-agree spec now cites
    the recorded values: the largest is Section 12 in each, 0.0696 page px after Part 2, 0.0782 page px in the
    Part 1 and step 3 stitches.
- A1. More lines over 120: done. The same `awk` check prints nothing for every file in `S/`.
- A2. `kept_outline` of a page with nothing kept: done. `test_kept_outline_refuses_a_page_with_nothing_kept`.
- A3. A ground G that is not finite: done. `test_scale_fit_refuses_a_ground_that_is_not_finite` (NaN and infinity).
- A4. `stitch.py` with no placed sheet: done. `PY S/stitch.py nosuchseries` prints "nosuchseries: no sheet has a
  placement in placed_agree, placed_lines, placed" (exit 1).
- A5. `stitch.py` arguments: done. `PY S/stitch.py` prints "the following arguments are required: series";
  `PY S/stitch.py 1921 x` prints "argument ft_per_px: invalid float value: 'x'" (both exit 2).
- A6. `seam_look.py` arguments: done. `PY S/seam_look.py 1921 20180102094348509` prints "the following arguments
  are required: sheet_b" (exit 2); the usage line offers `--before-tag` and `--after-tag`.
- A7. `tiling.py`: done. `PY S/tiling.py` prints "the following arguments are required: series" (exit 2).
  `PY S/tiling.py 1921 20180102094325427` lists 12 fitted candidates (three step 1 candidates, as the picks were
  made). `PY S/tiling.py nosuchseries` prints "nosuchseries: fewer than two placed sheets, nothing to measure
  against" (exit 1). The series-wide printout is unchanged (`diff` of before and after prints nothing). A sheet with
  no placement on today's map prints "-": every 1921 sheet has one, so this was read in the code (`tiling.py` line
  99), not run.
- A8. `place_fp.py` / `place_city.py` option as the last argument: done. `PY S/place_fp.py --side` and
  `PY S/place_city.py --windows` print "expected one argument" (exit 2).
- A9. `districts.py`: done. `PY S/districts.py` prints "the following arguments are required: command" (exit 2);
  `check` prints the same as before (`diff` prints nothing).
- A10. `stitch.py`'s docstring: done. It now opens its outputs with "Three pictures and a sidecar".

**Added in review** (beyond the listed items; each with its test):
- `write_series` refuses a folder it does not write, a series name starting with ".", and a sheet of another
  series, before it touches anything:
  `test_writing_refuses_other_folders_dotted_series_and_foreign_sheets_before_touching_anything`.
- A write cut short mid-swap leaves the old set on disk, and the next run puts it back:
  `test_a_failure_during_the_swap_keeps_the_old_set_and_the_next_run_puts_it_back`.
- A first-ever write cut short leaves no half-written set live, and recovery never drops a recorded set:
  `test_a_first_write_cut_short_between_its_renames_leaves_no_unrecorded_set`,
  `test_a_swap_cut_short_before_the_record_puts_back_the_old_folder_and_drops_the_first_ever_one`,
  `test_recovery_never_drops_a_recorded_set`, `test_a_first_write_cut_short_after_its_record_keeps_the_recorded_set`.
- `rerun_check` refuses to report success when it compared nothing (missing or empty snapshot, no pictures, no
  record), and is itself tested: `test_rerun_check_reports_a_snapshot_with_nothing_to_compare`,
  `test_rerun_check_passes_identical_transforms_and_reports_a_moved_one`,
  `test_same_record_accepts_only_the_added_tie_fields`.
- `stitch` writes `worst: null` (instead of stopping) for a sheet with no sampled px:
  `test_the_coarse_grid_error_is_kept_and_printed_with_or_without_samples`.
- `seam_look` refuses a stitched picture drawn without one of the two sheets:
  `test_seam_picture_refuses_a_stitched_picture_drawn_without_one_of_the_sheets`.
- Part B's overview: no dot or label hides another, a label is never nearer another dot than its own, ties on one
  printed crossing share one group whatever their order, and a tie without a street name is refused by name:
  `test_overview_dots_and_labels_never_hide_one_another`,
  `test_an_overview_label_is_never_nearer_another_dot_than_its_own`,
  `test_ties_on_one_printed_crossing_share_one_group_in_any_order`,
  `test_a_tie_without_a_street_name_is_refused_by_name`.
- Part C: the BEFORE caption says "same as step 3" only when every sheet's files are the same, each band's numbers
  are printed as measured, and the line picture's bars sit on the measured columns and stay 4 px or wider viewed
  whole: `test_before_caption_says_same_as_step_3_only_when_every_sheet_is`,
  `test_band_text_reports_each_band_as_measured`, `test_a_bar_sits_on_the_centre_of_the_column_the_measurement_picked`,
  `test_marks_stay_at_least_4_px_wide_when_the_line_picture_is_shrunk_to_1800_px`,
  `test_pieces_are_gridded_to_the_smallest_longer_side`.

### How "nothing moved" was shown

- Tests: `TESTS` gives `49 passed`.
- Placements and record (Step 2): `PY S/rerun_check.py 1921 D/leftovers-check/before` (against the snapshot taken
  before any code changed) printed:
  ```
  placed_tiled: 14 sheets byte-identical
  placed_agree: 14 sheets byte-identical
  record: identical apart from the added tie fields today_a, today_b
  ```
- Stitches (Step 3): the three stitches were redrawn (`PY S/stitch.py 1921 6.5`, with `--tag tiled` and
  `--tag step3`). Each printed 14 sheet lines, every coarse grid error under 0.1 page px; each sidecar has
  `grid_error_px` with 14 entries of 2,000 sampled px.
- Seams (Step 4): the two earlier seam pictures and the new Glen Park pair were redrawn.
- Pictures (Step 5): `PY S/rerun_check.py 1921 D/leftovers-check/before --pictures` printed the three lines above
  and `pictures: 11 byte-identical, 3 sidecars identical on their old keys` (9 stitched pictures, 2 seam pictures).

### Part B: the 36 "different today" crossings

From `D/agree/1921_different_today.txt` (and `.json`, one row per tie):
- 36 ties. Today's two crossings are 31.5 to 271.2 ft apart, median 77.5 ft.
  - same streets: 6, 31.5 to 76.2 ft apart, median 56.5 ft.
  - shares a street: 27, 40.8 to 157.8 ft apart, median 82.4 ft.
  - no street shared: 3, 44.0 to 271.2 ft apart, median 126.8 ft.
- Per pair of sheets: 10 on 094317284 / 094333266 (Bayview and the Bayshore streets); 5 on 094219795 / 094348509;
  4 each on 094142210 / 094149543, 094254223 / 100525362 and 094348509 / 100525362; 2 each on 094142210 /
  094308402 and 094149543 / 094156908; 1 each on five more pairs.
- The second crossing is the first one's nearest crossing of today's map in 34 of 36 (not in #24, Augusta vs
  Gaven at San Bruno Ave, and #27, Jerrold / Rankin vs Jerrold).
- The two sheets' own marks of the printed crossing: before median 22.9 ft, max 106.4 ft; after median 21.0 ft, max
  106.7 ft. In most ties the two marks lie closer together (median 21.0 ft) than today's two crossings do (median
  77.5 ft); in a few they are far apart (largest 106.7 ft, #9).
- 51 of the 72 marks lie nearer their own sheet's match than the other sheet's.

Pictures:
- `agree/1921_different_today_overview.jpg` (1800 x 1904 px). RESULT: every tie as a numbered dot on the 1921 map,
  green = same streets, magenta = shares a street, red = no street shared. Look at where they bunch: Van Ness
  Ave (1-3), 30th St, Randall St and San Jose Ave (19-22), the ten ties of 094317284 / 094333266 (23-32, among
  them Silver Ave, San Bruno Ave, Oakdale Ave, Jerrold Ave, Kirkwood Ave and Bay Shore Blvd) and Mission St (33,
  35, 36); #11 and #16 share one dot because they are the same printed crossing.
- `agree/1921_different_today_same_streets.jpg` (6 ties). RESULT: today's map has two crossings of the same two
  streets where the 1921 print has one. Look at #2 and #3 (Van Ness's two carriageways, drawn as two centre lines
  that join in X shapes at the block ends) and #34 (Monterey Blvd's two carriageways): the two rings sit on the two
  centre lines, and both sheets' dots sit between them, on the one printed crossing.
- `agree/1921_different_today_shares_a_street_1.jpg`, `_2.jpg`, `_3.jpg` (27 ties, 9 a page). RESULT: two
  neighbouring crossings along one street; each sheet picked a different one. Look at the rings: in every tie the
  orange and blue rings sit on two different crossings of today's map. Then the dots: in most ties the two sheets'
  dots sit close together (median 24.9 ft apart for this kind), between or beside the rings, for example #18 (7.6 ft,
  Nevada St), #23 (6.8 ft, Silver Ave at Barneveld vs Girard) and #33 (12.0 ft, Mission St at Guttenberg vs Foote).
  The far ones: #9 (106.7 ft; each dot sits beside its own sheet's ring), #4 (64.9 ft; A's dot south of both
  rings), #10 (57.5 ft), #5 (56.5 ft; both dots by B's ring, Main St), #22 (53.4 ft; each dot by its own ring) and
  #6 (51.3 ft; B's dot south of both rings). In #11 and #16 (Teresita Blvd) neither dot is on a ring: A's dot sits
  west of both rings, between them north to south, and the other sheet's dot also west of them.
- `agree/1921_different_today_no_street_shared.jpg` (3 ties). RESULT: the two matches are different places. Look
  at #15 (Diamond Heights): both dots sit on a crossing of the old 1921 grid, and today's two crossings (271 ft
  apart) are both off it; today's streets do not follow that grid. #26 is the Alemany freeway ramps and #30 is
  Elmira / Helena vs the I-280 northbound ramp.

### Part C: the Glen Park spot

Run: `PY S/spot_look.py 1921 5996500 2095500 6001000 2100500 --name glen_park --line-window 5999940 6000080
--line-sheets 20180102094219795,20180102094348509 --line-name "the old grid's east-edge north-south line"`
(printout in `D/agree/1921_spot_glen_park.txt`, numbers in `.json`). The box is drawn at 2.72 ft per px (1653 x
1836 px), the finest covering sheet's own scale.

**Which sheets.** Four sheets cover the box (share of the box after the seam step): 094219795 (blue) 71.5%,
094348509 (green) 61.3%, 100525362 (magenta) 23.1%, 094254223 (orange) 19.5%. A fifth, 094333266, came near but
keeps nothing in the box. The pair behind the crop is 094219795 (north) and 094348509 (south; the circled "SECTION
13" is printed on it).

**Ties in the box.** 72 ties of the record have their place in the box. How far apart the two sheets put each
shared crossing, before the seam step and after it:

| sheets | kind | ties | median, ft | largest, ft |
|---|---|---|---|---|
| 094219795 / 094348509 | neither on today's map | 23 | 39.4 -> 14.8 | 67.3 -> 35.2 |
| 094219795 / 094348509 | same crossing today | 20 | 29.4 -> 15.5 | 57.3 -> 50.3 |
| 094219795 / 094348509 | one on today's map | 6 | 52.0 -> 22.0 | 69.0 -> 37.6 |
| 094219795 / 094348509 | different today | 2 | 61.8 -> 40.5 | 78.9 -> 44.9 |
| 094219795 / 100525362 | neither on today's map | 3 | 28.7 -> 18.9 | 47.3 -> 33.2 |
| 094219795 / 100525362 | different today | 1 | 35.5 -> 25.6 | 35.5 -> 25.6 |
| 094219795 / 100525362 | same crossing today | 1 | 21.4 -> 10.9 | 21.4 -> 10.9 |
| 094219795 / 100525362 | one on today's map | 1 | 16.8 -> 7.3 | 16.8 -> 7.3 |
| 094348509 / 100525362 | neither on today's map | 9 | 15.7 -> 12.4 | 42.4 -> 37.1 |
| 094348509 / 100525362 | same crossing today | 6 | 9.9 -> 8.7 | 22.1 -> 17.4 |

**Crossings in the line window** (x 5,999,940 to 6,000,080 ft, the whole height of the box), after the seam step:
094219795 0, 094348509 0, 100525362 0, 094254223 7 (it prints a street there).

**The grid's east-edge line, band by band.** Each band is 250 ft tall (92 rows of 2.72 ft; the last band 88). In
each band, each sheet's line is the window's column inked in the most rows; "rows" says in how many of the band's
rows that column is inked. Each line's x is read to 1 px = 2.72 ft. Offset = green (094348509) minus blue
(094219795), in ft. Before is Part 1 (for these four sheets the same as step 3); after is with the tie points.

```
             BEFORE                                         AFTER
      y      blue x   rows   green x   rows   offset       blue x   rows   green x   rows   offset
2100375     5999954  12/92         -   0/92        -      5999949  12/92         -   0/92        -
2100124     5999957   8/92         -   0/92        -      5999949   7/92         -   0/92        -
2099874     6000017  28/92         -   0/92        -      5999940  25/92         -   0/92        -
2099623     5999989  33/92         -   0/92        -      5999954  32/92         -   0/92        -
2099373     6000033  30/92         -   0/92        -      5999940  31/92         -   0/92        -
2099122     6000011  35/92   6000028  13/92    +16.3      5999946  35/92   6000044  20/92    +98.0
2098872     5999979  26/92   6000030  58/92    +51.7      5999987  28/92   6000068  52/92    +81.7
2098621     5999951  28/92   6000030  82/92    +79.0      5999946  28/92   6000044  88/92    +98.0
2098371     6000038  63/92   6000028  92/92    -10.9      6000033  64/92   6000036  92/92     +2.7
2098120     6000033  92/92   6000028  92/92     -5.4      6000030  92/92   6000036  92/92     +5.4
2097870     6000030  92/92   6000030  92/92     +0.0      6000025  92/92   6000036  92/92    +10.9
2097619     6000019  92/92   6000028  92/92     +8.2      6000017  92/92   6000033  92/92    +16.3
2097369     6000014  92/92   6000028  92/92    +13.6      6000014  92/92   6000030  92/92    +16.3
2097118     6000006  92/92   6000022  92/92    +16.3      6000008  92/92   6000025  92/92    +16.3
2096868     6000003  92/92   6000022  81/92    +19.1      6000006  92/92   6000022  82/92    +16.3
2096617     6000000  92/92   6000019  77/92    +19.1      6000003  92/92   6000019  76/92    +16.3
2096367     5999995  52/92   6000017  92/92    +21.8      6000000  56/92   6000017  92/92    +16.3
2096116           -   0/92   6000014  75/92        -            -   0/92   6000014  76/92        -
2095866           -   0/92   6000011  92/92        -            -   0/92   6000011  92/92        -
2095621           -   0/88   6000011  88/88        -            -   0/88   6000011  88/88        -
```

**Which bands do not measure the line** (an observation from the table and the line picture; nothing in the code
judges, marks or drops a band, and there is no cut-off):
- y 2,099,122, 2,098,872 and 2,098,621: blue's column is inked in only 26 to 35 of 92 rows, before and after. In
  the line picture these bands hold no blue north-south line at all, only blue hatching strokes. Green's part there
  is the top arc of the circled "SECTION 13", with green's map-area edge just above it (band 2,099,122, green 13
  and 20 of 92 rows), the circle itself (band 2,098,872, 52 and 58 rows), and then the circle's lower part with the
  start of green's own line (band 2,098,621, 82 and 88 rows). So the +16 to +98 ft there pair blue's hatching with
  green's circle or line; they are not two copies of one printed line.
- North of y 2,099,248 only blue has ink in the window (7 to 33 of 92 rows, hatching and lettering), so no offset.
- South of y 2,096,242 only green has ink (75 to 92 rows), so no offset.
- Blue's line begins in band 2,098,371 (63 and 64 of 92 rows) and is whole (92 of 92) from 2,098,120 to 2,096,617.
  The nine bands from 2,098,371 to 2,096,367 measure the line in both sheets.

**What the numbers show, and what they do not.**
- Before the seam step, the two copies of the line cross over: green 10.9 ft west of blue at y 2,098,371, on top
  of it at 2,097,870, and up to 21.8 ft east of it at 2,096,367. After it, they run side by side: green 16.3 ft
  (6 px) east of blue in every band from 2,097,619 south, and 2.7 to 10.9 ft east further north. The cross-over
  went away; a gap of 16.3 ft is left.
- Neither sheet has a single scan crossing in the window, so no tie sits on this line. All 51 ties of the pair in
  the box lie west of it (x 5,999,702 ft or less; after the seam step the line is at x 6,000,000 to 6,000,036 in
  the nine bands that measure it).
- The three ties nearest the stretch where the gap is 16.3 ft lie at x about 5,999,670 to 5,999,700, some 300 ft
  west of the line. After the seam step they end 16.1 ft apart (y 2,096,691), 19.3 ft (y 2,096,475) and 35.2 ft
  (y 2,096,069): about as far apart as the line's gap (16.1 ft is within the 2.7 ft the line is read to), or further.
- The other side: of the pair's 51 ties in the box, 22 end 16.3 ft or more apart, and the rest less, the 16.1 ft
  tie above among them (median of all 51: 15.6 ft; largest 50.3 ft). The 23 "neither" ties end 14.8 ft apart
  (median), up to 35.2 ft. A tie within the rows where the gap is 16.3 ft, at x 5,999,617, y 2,097,555, ends 5.6 ft
  apart.
- The two measures are not the same kind: a tie's "ft apart" is the straight-line distance between the two sheets'
  marks; the line's offset is east-west only.
- So the numbers show that this line has no crossing and therefore no tie, and that the cross-over went away. They
  do not separate whether the 16 ft left over comes from the missing tie or from the leftover the ties themselves
  keep.

Pictures:
- `agree/1921_spot_glen_park.jpg` (3438 x 4362 px). RESULT: the Glen Park box (the old 1921 grid with the circled
  "SECTION 13"), before (top row) and after (bottom row); left as the stitched picture draws it, right each sheet's
  ink in its own colour. Look at the right-hand panels: before, blue and green dots sit apart in pairs along the
  grid streets and the Glen Ave diagonal shows as a blue and a green line; after, most pairs are one dot and the
  diagonal is one dark line. The grid's east edge, under the "line window" bracket, is crowded here with hatching
  and the dashed map-area edges; read it in the line picture below.
- `agree/1921_spot_glen_park_line.jpg` (5756 x 7183 px). RESULT: the line window alone, enlarged 6 times, with
  every band's numbers beside it. Look at the two middle strips of each piece ("BEFORE lines", "AFTER lines"):
  one bar per sheet at the measured column. In the right-hand piece, before, the bars start as one dark bar (y
  2,097,870) and move apart down the strip; after, they stand apart by the same white gap (16.3 ft) in every band
  from y 2,097,619 south, a little narrower (10.9 ft) just above.
  In the left-hand piece blue's bars jump about from band to band north of y 2,098,371: those are the hatching
  readings named above. In its last two bands (y 2,098,371 and 2,098,120), before, green's bar stands west of
  blue's; after, east of it.
- `agree/1921_seam_20180102094219795_20180102094348509.jpg` (3140 x 711 px; 114 shared crossings, 28 not on
  today's map). RESULT: the overlap of the two Glen Park sheets, before (left) and after (right) the seam step, each
  shared crossing as an orange dot (094219795) and a blue dot (094348509), yellow ring = not on today's map. Look
  at the old grid with the yellow rings on the right of each half: before, orange dots peek out beside the blue
  ones; after, the blue dots cover almost all of them.

### Calls made along the way (for the owner)

- **The scale-fit guard (item 11) stays a refusal** when the series' fitted share is exactly 1. That happens only
  when two sheets' picks have the same ground to the last bit, like the same input twice. The alternative: treat it
  as "no scale evidence". If the refusal is wrong, such a series stops with an error instead of placing. 1921 never
  reaches it.
- **Part B's pictures were changed for readability during review** (drawing only; the numbers and the json did
  not change): each panel labelled A or B, a dark border round it and a wider gap; every panel the same 600 ft
  square (600 x 600 px); the overview gives ties on one printed crossing one dot and label ("11 / 16"), pushes
  dots apart, and never puts a label nearer another dot; at most 9 ties a page (so "shares a street" has three
  pages); today's other street lines pale and thinner; the sheet's own dot larger (radius 10) with a white halo;
  grey where a sheet has no map; panel tops lined up.
- **Part C's pictures were changed for readability during review** (drawing only; the numbers did not change):
  each sheet's map-area edge drawn dashed and keyed as not printed, with the printed ink drawn over it; tie dots
  radius 10 with a white halo; a title saying what the picture is of; the line window moved to a picture of its
  own, enlarged, with equal bars per sheet per band (dark where they coincide, white between them where apart);
  the BEFORE caption checked against the step 3 files; the 2.72 ft reading resolution stated.
- **In Part C three northern bands are reported, not dropped.** The table gives, for every band, how many rows
  each sheet's column inks, and the bands that are not the line are named above by observation. No cut-off was
  added.

### Questions for the owner (kept from above)

1. Is the Glen Park spot the one in your crop, and did you mean this east-edge line, or the last street / the
   diagonal? (The spot picture shows the grid's streets and the diagonal; the line picture shows the east-edge
   line.)
2. Which print is right at the grid's east edge (094254223's street, or the single line of 094219795 and
   094348509)? This is a reading of the maps, so it is yours.
3. Having seen the Part B pictures: does any of the three kinds need a rule? Nothing is decided here.
