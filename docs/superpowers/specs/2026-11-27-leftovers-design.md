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
  the second is the first one's nearest crossing on today's map. The two sheets' own marks of the printed crossing are only
  2.6-106.4 ft apart before the seam step (median 22.9), 21.0 median after: the sheets agree with each other on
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

(Filled in by the plan's last task.)
