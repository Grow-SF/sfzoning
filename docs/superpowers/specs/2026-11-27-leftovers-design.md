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

- **Never a block off.** The two crossings of today's map are 31.5-271.2 ft apart, median 77.5 ft. In 34 of 36 the
  second is the first one's nearest crossing on today's map. The two sheets' own marks of the printed crossing are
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
  copies of the line are -10.9 to +19.1 ft apart before and +5.4 to +16.3 ft after, measured band by band in the
  nine bands that hold the line in both sheets (094348509 minus 094219795; Results, Part C). 094254223 prints a
  street there instead (edges at about x 6,000,002 and 6,000,068) and shares no crossing with 094348509 at all. In
  the darker-wins stitched picture these give two to four parallel lines within about 70 ft along the grid's east
  side (a planning-time reading by eye; the Results do not measure it).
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
- Pictures and numbers (not committed): `agree/1921_different_today_*.jpg`, `.json` and the printout `.txt`;
  `agree/1921_spot_glen_park.jpg`, `agree/1921_spot_glen_park_line.jpg`, `.json` and the printout `.txt`;
  `agree/1921_seam_20180102094219795_20180102094348509.jpg`.

## Questions only the owner can answer

1. **Is this your spot?** I cannot see your crop. I found the old grid with the circled "SECTION 13" between Mount
   Davidson and Glen Park. Were the doubled lines you meant the grid's east edge line (three sheets, no crossings,
   untouched by the seam step), or the last street and the Glen Ave diagonal one block in (doubled before, pulled
   together by the seam step)? The Part C picture shows both.
2. **Which print is right at the grid's east edge?** 094219795 and 094348509 draw a single line there with the grid
   to the west (094348509 hatches the land east of it with no streets); 094254223 draws a street there with blocks
   to the east and hatched land to the west. Whether 094254223's west street edge is the same printed line as the
   other two decides whether the sheets disagree there by about 9 ft or by 23-32 ft (planning-time readings; the
   Results do not measure 094254223's street). This is a reading of the maps, so it is yours.
3. After the Part B pictures: does any of the three kinds need a rule? (Your earlier answer was "will need to see
   what you mean"; nothing is decided here.)

## Results

Run on 2026-11-27 at commit 91d00c0, cost $0. Paths in this section are under `pipeline/` (`S` =
`scripts/spikes/street-fingerprint-2026-11-27`, `D` = `data/place/street-fingerprint`); pictures are under `D/`.
Tests named below are in `S/test_fingerprint.py`. Each command check below was run by the task that made the
change (its report is in `.superpowers/sdd/2026-11-27-leftovers/`); the `awk` line check and `tiling.py
nosuchseries` were run in the last task. The final review's fixes (commit 767200f) reran the Glen Park spot and Part
B; Part C below is from that rerun.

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

**Final review** (the whole-branch review's findings, each done, with its test or check):
- F1. The grey-level cut-off of 128 is gone. The Part C line is read by summed darkness with no threshold, and the
  ink is drawn by blending with no threshold (see "How the line is read" in Part C):
  `test_line_offsets_read_each_sheets_line_band_by_band`,
  `test_darkness_has_no_threshold_and_nothing_outside_the_map_area`,
  `test_ink_is_blended_by_darkness_and_coinciding_ink_multiplies`, `test_band_text_reports_each_band_as_measured`.
  `grep` finds no "rows inked" wording and no `INK` left in `spot_look.py`.
- F2. The BEFORE caption compares `placed_tiled` with step 3's own file, `placed_lines` first, then `placed`:
  `test_before_caption_says_same_as_step_3_only_when_every_sheet_is`.
- F3. `rerun_check` reports a key that is new in the record, and a sidecar key other than `grid_error_px`. One
  exception: a new, empty `stale` record is accepted and named in the printout:
  `test_same_record_accepts_only_the_added_tie_fields`, `test_a_sidecar_may_gain_only_the_grid_error`,
  `test_a_new_stale_record_passes_only_when_empty_and_is_named`.
- F4. `spot_look.py` refuses bad arguments before it warps anything, and says what was given and what is needed:
  `test_spot_refuses_bad_arguments_before_any_warping` (10 cases),
  `test_spot_refuses_a_line_sheet_that_cannot_reach_the_box_before_any_warping`.
- F5. A sheet with no placement is left out with a message and listed in the json (`left_out`):
  `test_a_sheet_without_a_placement_is_left_out_by_name`.
- F6. The spot key says "Each row is the whole box" and gives the 3 px panel border; the line key gives the strip
  border from `mark_sizes`. The docstrings, usage text, option help and keys of `spot_look.py` and `diff_today.py`
  were read against the code. Part B's key now says each panel is the sheet sampled at the finer of the two
  sheets' own ft per px, then enlarged without smoothing. `diff_today.py 1921` was rerun and its json is
  byte-identical (`cmp`).
- F7. The line picture's layout note now says when the mark sizes did not settle. This was checked by reading the
  code; no test.
- F8. This doc's design sections: the recon offsets are replaced by the measured ones, the unmeasured readings are
  marked as planning-time readings, the typo is fixed, the "35 of 36" is counted from the json, and the Outputs list
  is complete.
- F9. The sheets-agree spec points to Part C beside its two "Glen Park / Sunnyside pair" passages.
- D1. Every script that reads the placements or the record refuses a set cut short mid-write ("an interrupted
  write of 1921 was found: run agree_series.py 1921 again"). These are `stitch.py`, `seam_look.py`,
  `diff_today.py`, `spot_look.py`, `rerun_check.py` and `tiling.py`; `warpbox.py` reads only for those scripts. A
  stitch whose kinds hold neither folder (the step 3 stitch) reads none of that set and is not refused:
  `test_readers_refuse_a_swap_cut_short` (4 states),
  `test_readers_refuse_a_first_write_cut_short_and_a_putting_back_cut_short`,
  `test_readers_accept_a_whole_set_with_or_without_leftovers_of_a_finished_or_unstarted_swap`,
  `test_every_reader_of_the_set_refuses_one_cut_short`.
- D2. `FOLDERS` lives in one light module, `series_set.py`:
  `test_rerun_check_and_agree_series_share_one_folder_list`.
- D3. `write_series` refuses a part of the set: `test_writing_refuses_part_of_the_set_before_touching_anything`.
- D4. The `BORDER_STEP_PX` comment now says it finds candidates only. This was checked by reading; no test.
- D5. The sheets-agree spec's prose lines over 120 characters are re-wrapped and no word changed (`git diff
  --word-diff`). Its four table rows over 120 characters stay, because a table row cannot be wrapped.
- Re-review of the fixes (all done):
  - `tiling.py` reads `placed_agree` and now refuses a cut-short set too. It was added to
    `test_every_reader_of_the_set_refuses_one_cut_short`, and a grep of S/ for every read of the set lists no
    other reader.
  - F4's case count was corrected to 10.
  - "How the line is read" says "up to 3 px", and "11 of the 12" with what the 12th was.
  - `rerun_check` names the new sidecar keys it found and accepted:
    `test_the_pictures_line_names_the_new_sidecar_keys_found`.
  - The line-picture caption says how much white each offset leaves between the bars: a 1 px hairline at
    8.2 ft, which the number beside the band carries when the picture is viewed whole.
  - Exactly tied columns are read at the centre of their run:
    `test_equally_dark_columns_are_read_at_the_centre_of_their_run`. The Glen Park spot was rerun: its json and
    spot picture are byte-identical (`cmp`). The line picture differs only in its key, which now adds "half a px
    where equally dark columns tie"; its size and layout are unchanged.
- Tidy-ups in `diff_today.py`: two spacing typos are fixed, and a name that was bound a second time for no reason is
  dropped. Its json is byte-identical.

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
- **After the final review's fixes, its rulings and its re-review**, the tests gave `76 passed`, and the same
  command printed (exit 0):
  ```
  placed_tiled: 14 sheets byte-identical
  placed_agree: 14 sheets byte-identical
  record: identical apart from the added tie fields today_a, today_b
  pictures: 11 byte-identical, 3 sidecars identical on their old keys; new keys found and accepted: grid_error_px, stale
  pictures: stitched/1921_stitched_step3.json stale: {} where the snapshot has no such key (nothing stale)
  ```
  `grid_error_px` is the field this batch adds to each sidecar. The last line is about `stale`, the one sidecar key
  the snapshot lacks. `stale` is the sidecar's record of placements that are
  out of date. `stitch.py` has written it since commit 25f4d76, which is older than this branch, but the snapshot's
  step 3 sidecar came from an older run. Today's value is empty: nothing stale. The check accepts a new `stale` only
  when it is empty, and says so in this line. A `stale` that names a sheet is reported as a difference
  (`test_a_new_stale_record_passes_only_when_empty_and_is_named`). `diff_today.py 1921` was rerun after its key
  text changed, and its json is byte-identical to before (`cmp`). The Glen Park spot was rerun with the new line
  reading (Part C).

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
  106.7 ft. In 35 of the 36 ties the two marks end closer together than today's two crossings are (counted from
  each row's `after_ft` and `gap_ft` in the json; medians 21.0 and 77.5 ft); the one exception is #9, where the
  marks end 106.7 ft apart and today's crossings are 96.6 ft apart.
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

**How the line is read.** The line is read one band at a time. Each band is 250 ft tall: 92 rows of 2.72 ft, and
the last band 88 rows. In each band, each sheet's line is the window's column with
the most ink, adding up each px's darkness down the band. A px's darkness runs from 0 for white to 1 for black, and
it is 0 outside the sheet's map area. No grey level is used as a cut-off.

The "ink share" beside each column is that sum divided by the band's rows. 1.00 means solid black all the way down;
0 means blank. A sheet with no darkness at all in a band has no reading ("-").

Each line's x is read to 1 px (2.72 ft). Where adjacent columns are exactly equally dark, x is their centre, so it
can fall on a half px; no Glen Park reading has such a tie. The printed line is 2 to 3 px wide (5 to 8 ft) at this
scale. So an offset between the two sheets is good to about one px each way, and a difference of 2.7 ft between two
bands is within that.

The plan first read the line as the column with the most rows darker than grey 128. That reading leaned west. Where
the line is 2 or 3 columns wide, those columns were all darker than 128 in every row, and the tie went to the
westmost. With the grey level chosen it moved by up to 3 px; some readings did not move at all.

The final review removed that cut-off. Of the 36 readings in the nine bands that hold the line, 12 moved 1 px east
under the new reading, and none moved further.
- **11 of the 12** were such ties: the new column is the darkest of the tied ones.
- **The 12th** (before, blue, y 2,096,367, where blue's line ends; south of it blue has no ink) was not a tie. The
  new column has more summed darkness (50 against 46), though one fewer row darker than 128 (51 against 52). The
  comparison is in
`D/plan-scratch/f1_ink_share_compare.txt` and `f1b_ties.txt` (not committed).

Offset = green (094348509) minus blue (094219795), in ft. Before is Part 1 (for these four sheets the same as step 3);
after is with the tie points.

```
             BEFORE                                         AFTER
      y      blue x  share   green x  share   offset       blue x  share   green x  share   offset
2100375     5999954   0.13         -   0.00        -      5999949   0.13         -   0.00        -
2100124     5999957   0.08         -   0.00        -      5999951   0.09         -   0.00        -
2099874     5999940   0.29         -   0.00        -      6000011   0.27         -   0.00        -
2099623     5999962   0.36         -   0.00        -      5999981   0.35         -   0.00        -
2099373     6000033   0.32         -   0.00        -      5999940   0.33         -   0.00        -
2099122     5999957   0.37   6000028   0.13    +70.8      5999946   0.37   6000044   0.20    +98.0
2098872     5999976   0.27   6000033   0.60    +57.2      5999984   0.28   6000071   0.55    +87.1
2098621     5999951   0.29   6000030   0.87    +79.0      5999946   0.30   6000041   0.92    +95.3
2098371     6000038   0.67   6000028   0.99    -10.9      6000033   0.70   6000038   0.99     +5.4
2098120     6000036   0.99   6000028   0.99     -8.2      6000030   0.99   6000036   0.99     +5.4
2097870     6000030   0.94   6000030   0.98     +0.0      6000028   0.95   6000036   0.98     +8.2
2097619     6000022   0.98   6000030   0.98     +8.2      6000019   0.98   6000033   0.97    +13.6
2097369     6000014   0.97   6000028   0.95    +13.6      6000014   0.98   6000030   0.93    +16.3
2097118     6000008   0.99   6000025   0.97    +16.3      6000011   0.99   6000025   0.95    +13.6
2096868     6000006   0.98   6000022   0.85    +16.3      6000006   0.98   6000022   0.85    +16.3
2096617     6000000   0.98   6000019   0.81    +19.1      6000006   0.98   6000019   0.80    +13.6
2096367     5999998   0.55   6000017   0.98    +19.1      6000000   0.59   6000017   0.98    +16.3
2096116           -   0.00   6000014   0.78        -            -   0.00   6000014   0.78        -
2095866           -   0.00   6000011   0.94        -            -   0.00   6000014   0.95        -
2095621           -   0.00   6000011   0.97        -            -   0.00   6000011   0.97        -
```

**Which bands do not measure the line.** This is read from the table and the line picture. Nothing in the code
judges, marks or drops a band, and there is no cut-off.
- **y 2,099,122, 2,098,872 and 2,098,621.** Blue's ink share is only 0.27 to 0.37, before and after. In the line
  picture these bands hold no blue north-south line at all, only blue hatching strokes.
  - Green's part there is the "SECTION 13" circle. At 2,099,122 it is the circle's top arc, with green's map-area
    edge just above it (share 0.13 before, 0.20 after). At 2,098,872 it is the circle itself (0.60 and 0.55). At
    2,098,621 it is the circle's lower part where green's own line begins (0.87 and 0.92).
  - So the +57 to +98 ft offsets there pair blue's hatching with green's circle or line. They are not two copies of
    one printed line.
  - Blue's column in these bands jumps from band to band, and between the two readings (for example +16.3 ft under
    the old reading and +70.8 ft under the new one at 2,099,122, before). That is expected where there is no line
    to find.
- **North of y 2,099,248.** Only blue has ink in the window (share 0.08 to 0.36: hatching and lettering), so there
  is no offset.
- **South of y 2,096,242.** Only green has ink (share 0.78 to 0.97), so there is no offset.
- **Where the line is read.** Blue's line begins in band 2,098,371 (share 0.67 before, 0.70 after). It is nearly
  solid (0.94 to 0.99) from 2,098,120 to 2,096,617, and half the band at 2,096,367 (0.55 and 0.59), where it ends.
  The nine bands from 2,098,371 to 2,096,367 measure the line in both sheets.

**What the numbers show, and what they do not.**
- **Before the seam step,** the two copies of the line cross over. Green is 10.9 ft west of blue at y 2,098,371, on
  top of it at 2,097,870, and up to 19.1 ft east of it at 2,096,617 and 2,096,367.
- **After it,** they run side by side. Green is 13.6 to 16.3 ft (5 or 6 px) east of blue in every band from
  2,097,619 south, and 5.4 to 8.2 ft east further north. The cross-over went away, and a gap of 13.6 to 16.3 ft is
  left.
- **No tie sits on this line.** Neither sheet has a single scan crossing in the window. All 51 ties of the pair in
  the box lie west of it, at x 5,999,702 ft or less. After the seam step the line is at x 6,000,000 to 6,000,038 in
  the nine bands that measure it.
- **The three nearest ties.** These are the ties nearest the stretch where the gap is 13.6 to 16.3 ft. They lie at
  x about 5,999,670 to 5,999,700, some 300 ft west of the line. After the seam step they end 16.1 ft apart
  (y 2,096,691), 19.3 ft apart (y 2,096,475) and 35.2 ft apart (y 2,096,069). That is about as far apart as the
  line's two copies, or further.
- **The pair's other ties.** Of the pair's 51 ties in the box:
  - 22 end 16.3 ft or more apart;
  - 10 end between 13.6 and 16.3 ft apart, the 16.1 ft tie above among them;
  - 19 end less than 13.6 ft apart.

  The median of all 51 is 15.6 ft, inside the line's 13.6 to 16.3 ft, and the largest is 50.3 ft. The 23
  "neither" ties end 14.8 ft apart (median), up to 35.2 ft. A tie within the rows of that stretch, at x 5,999,617,
  y 2,097,555, ends 5.6 ft apart.
- **Two different measures.** A tie's "ft apart" is the straight-line distance between the two sheets' marks. The
  line's offset is east-west only.
- **So:** the numbers show that this line has no crossing and therefore no tie, and that the cross-over went away.
  They do not separate whether the 14 to 16 ft left over comes from the missing tie or from the leftover the ties
  themselves keep.

Pictures:
- `agree/1921_spot_glen_park.jpg` (3438 x 4362 px). RESULT: the Glen Park box (the old 1921 grid with the circled
  "SECTION 13"), before (top row) and after (bottom row); left as the stitched picture draws it, right each sheet's
  ink in its own colour. Look at the right-hand panels: before, blue and green dots sit apart in pairs along the
  grid streets and the Glen Ave diagonal shows as a blue and a green line; after, most pairs are one dot and the
  diagonal is one dark line. The grid's east edge, under the "line window" bracket, is crowded here with hatching
  and the dashed map-area edges; read it in the line picture below.
- `agree/1921_spot_glen_park_line.jpg` (5792 x 7301 px). RESULT: the line window alone, enlarged 6 times, in two
  pieces of 10 bands, with every band's numbers beside it.
  - Look at the two middle strips of each piece ("BEFORE lines", "AFTER lines"). They hold one bar per sheet at
    the measured column, and each bar sits on its sheet's line in the print strip beside it.
  - How much white shows between two bars: each bar is 17 px wide, and each px of offset is 6 px apart at this
    enlargement. So 2 px of offset (5.4 ft) makes the bars overlap by 5 px, and 3 px (8.2 ft) leaves 1 px of white.
    That 1 px is a hairline at full size and is gone when the picture is shrunk to fit a screen; there the number
    beside the band carries the difference. 4 px (10.9 ft) or more leaves 7 px of white or more.
  - In the right-hand piece, before, the bars start as one dark bar (y 2,097,870, 0 ft). They are a hairline apart
    at 2,097,619 (8.2 ft), and further apart south of that.
  - After, at 2,097,870 (8.2 ft) the bars are a hairline apart. From 2,097,619 to 2,096,367 (13.6 to 16.3 ft) they
    stand apart with 13 to 19 px of white between them.
  - South of 2,096,367 blue has no ink, so only green's bar is drawn, before and after.
  - In the left-hand piece, blue's bars jump about from band to band north of y 2,098,371: those are the hatching
    readings named above.
  - In its last two bands (y 2,098,371 and 2,098,120), before, green's bar is west of blue's: 7 px of white at
    10.9 ft, and a hairline at 8.2 ft. After, green's bar is east of blue's and overlaps it by 5 px in both bands
    (5.4 ft).
  - The print strips draw each px blended from white toward its sheet's colour by how dark the scan is. So the ink
    has soft, pale edges, not the hard edges of the earlier threshold picture.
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
- **In Part C three northern bands are reported, not dropped.** The table gives each sheet's ink share for every
  band, and the bands that are not the line are named above by observation. No cut-off was added.
- **The 128 grey-level cut-off the plan set for Part C was removed in the final review.** The line is now the column
  with the most summed darkness, and its ink share is reported beside it. The pictures draw ink by blending white
  toward each sheet's colour by darkness. Neither uses any cut-off. This moved 12 of the 36 line readings in the
  nine line bands by 1 px (2.72 ft) east, and none further.
  - In 11 of the 12, the old reading leaned west through how ties between equally inked columns were broken.
  - The 12th was not a tie: the new column has more summed darkness, though one fewer row darker than 128.
  - With the grey level chosen, the old reading moved by up to 3 px ("How the line is read").
  - Exact ties in summed darkness are now read at the centre of the run of adjacent tied columns, so a saturated
    or 1-bit line two or three columns wide is read at its middle, not its west edge. An equal sum in a column
    apart from that run is not joined to it: the westmost run is read.
  As a result the gap left after the seam step reads 13.6 to 16.3 ft, where the old reading gave 16.3 ft.
- **Part B's panels stay as drawn** (final review). Each sheet is sampled bilinearly at the finer sheet's own ft
  per px, then enlarged to 600 px nearest-neighbour by a factor that is not a whole number, so a panel is slightly
  soft. This is display only; the key now says how the panel is sampled.

### Found, not changed here

- The straight-line step (`lines.py`, used for Lake Merced) decides what is ink with a grey level of 128. That is
  the same kind of hand-picked cut-off the final review removed from the Glen Park line reading. It was left alone
  because changing it could move a placement. It needs your word and its own measured replacement.
- `diag_candidates_lines.py` (a diagnostic script for that step) uses the same grey level of 128.

### Questions for the owner (kept from above)

1. Is the Glen Park spot the one in your crop, and did you mean this east-edge line, or the last street / the
   diagonal? (The spot picture shows the grid's streets and the diagonal; the line picture shows the east-edge
   line.)
2. Which print is right at the grid's east edge (094254223's street, or the single line of 094219795 and
   094348509)? This is a reading of the maps, so it is yours.
3. Having seen the Part B pictures: does any of the three kinds need a rule? Nothing is decided here.
