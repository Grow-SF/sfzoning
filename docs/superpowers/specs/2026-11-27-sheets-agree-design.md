# Make the sheets of a series agree with each other (spike design)

Date: 2026-11-27. Branch `placement-one-process` (local). Spike folder
`pipeline/scripts/spikes/street-fingerprint-2026-11-27/`. Results under `pipeline/data/place/street-fingerprint/`.
Measurements for this design: `pipeline/data/place/street-fingerprint/plan-scratch/m1..m8_*.py` (throwaway, $0).

## Intent

The street-fingerprint placement places each sheet on its own. On 1921 it gets 13 of 14 sheets right. The Bayview
sheet (1921/20180102094325427) lands about 3,960 ft off, because step 3 counts matches and wrong spots over denser
parts of today's map count more. The owner approved "make the sheets of a series agree with each other", in two
parts:

1. **Tiling.** Pick each sheet's placement so the series tiles the city, with the ground measured by map area.
   Owner, after a re-pick put Lake Merced at more than twice its size: "your scale adjustments should have some uhhh
   guidelines?" So the pick also uses the sheet's scale as evidence.
2. **Seams.** Once every sheet is in its place, use the crossings that two neighbouring sheets both drew where they
   overlap as extra control, so the two sheets agree there. This includes crossings that are not on today's map,
   like the old grid at Glen Park / Sunnyside that the owner pointed at.

## Goals

- Bayview goes to its right candidate. Lake Merced (1921/20180102094355582) and the other 12 sheets keep theirs.
- No hand-picked cut-offs. Every number is measured from the series, or it is an engineering constant that does not
  change the answer, flagged as such.
- Seams: report how far apart the two sheets put each shared crossing, before and after, by kind of crossing.
  Control points already pinned by today's crossings must stay where they are.
- Keep the existing outputs working. `stitch.py` and `tiling.py` pick up the new placements.

## Non-goals

- No change to steps 1-3, `lines.py` or the pipeline (`src/sfzmaps`). Other series have no street readings yet.
- No new search for candidates. Part 1 chooses among the candidates that step 3 already fits (`_spikes`).
- No tuning when a check fails. Stop and report.

## What was measured (1921, the 14 non-duplicate map sheets, `FP_CANDIDATES=3`)

**Candidates** (m1). Each sheet has 12 fitted candidates. Step 3's pick (its best score) is candidate 1. Bayview's
right candidate is its 4th: score 5,574, 67 ft from today's placement. Its pick has score 13,696 and is 3,958 ft off.
Lake Merced's candidate 1 (score 350) is right.

**Legitimate overlap** (m2). Today's placements were used here only to measure. The share of each sheet's kept area
that other sheets also cover is 13-58%. The 1921 sheets draw whole rectangles, and they repeat wide bands of their
neighbours' ground. So an overlap share is no cut-off between right and wrong. Bayview's wrong pick lies 69% over
others and its right candidate 29%, while the right Potrero sheet lies 58% over others.

**Score forms** (m4, m5):

| Score for each candidate | Bayview | Others |
|---|---|---|
| step 3 score x share of new area | wrong (4,288 against 3,967) | - |
| matches x share of new area | right | narrow margin on 142210 (354 against 324) |
| sqrt(2 x step 3 score) x share of new area | right (70.1 against 53.3) | all right |

With the last form, all 14 sheets are right. Four shuffled orders, starting from step 3's picks, give the same
picks, each settling in 2 passes. Four random starts give the same picks too, in 3 passes. Maximising the sum over
the whole series instead gives the same answer.

**Scale** (m3; coordinator's facts checked against the page files). Every 1921 PDF embeds its scan at 300 dpi.
Twelve pages are letter width (612 x ~795 pt). 1921/20180102094333266 is 1584 x 794 pt, and Section 12
(100525362) is 1296 x 1000 pt. Today's placements give these ft per px: one group at 4.65-4.73 (7 sheets), one at
5.17-5.27 (5), Bayview 5.39, and Section 12 2.72. That is 1,394-1,618 ft per paper inch, but 816 for Section 12. So
the sheets share no scale, no ft per paper inch, and no ground per page side.

Spread across the 14 sheets, as the log, with its median absolute deviation (MAD) and the largest deviation:

| Quantity | MAD | Largest deviation |
|---|---|---|
| ft per px | 0.053 | 0.55 |
| ground per page's short side | 0.053 | 0.20 |
| ground per page's long side | 0.052 | 0.63 |
| **ground covered by the kept area's short side** | **0.006** | **0.023** |
| ground covered by the kept area's long side | 0.040 | 0.19 |
| ground covered by the square root of the kept area | 0.029 | 0.10 |

The ground the kept area's short side covers (the kept area is the page inside the frame, after the frame cut) is
9,627-10,060 ft on every sheet, including Section 12 and the double-width sheet. In this design it is called G. All
candidates of the series span G = 4,817-21,729 ft. The wrong Lake Merced candidates seen earlier were at about
11.3 ft per px, about 2.2 x G.

**Seams** (m6, with the picks above, Lake Merced with its straight lines). The two sheets' crossings were matched
where their kept areas overlap, as described in Part 2. That gives 1,246 shared crossings over 24 sheet pairs:

| Kind of shared crossing | Count | Apart now, median / 90th percentile |
|---|---|---|
| both sheets matched it to today's map | 957 | 10.7 / 34.9 ft |
| one sheet matched it to today's map | 58 | 48.9 / 94.2 ft |
| neither sheet matched it to today's map | 231 | 30.0 / 64.5 ft |

One refit (Part 2) brought the last two kinds to 27.6 and 14.2 ft median. That run used Lake Merced's lines refit
again from its street fit, not its saved `placed_lines` placement. Each sheet's own control points moved 0.0-1.1 ft
median, and 0.6-30 ft at the most. No page centre moved by more than 1 ft.

## Part 1: pick placements so the series tiles the city

Approaches considered:

- **A. Step 3's score counted on today's crossings no other sheet matches** (`repick.py`, tried today). It fixes
  Bayview but breaks Lake Merced: all of that sheet's crossings lie in the strip it shares with the Sunset sheet.
- **B. Step 3's score x the share of the candidate's area no other pick covers** (m2). Rejected: the score grows
  with the square of the number of matches, so the area share cannot outweigh it. Bayview stays wrong.
- **C. Chosen: evidence x share of new area x scale fit**, defined below. It is right on all 14 sheets, for every
  order and start tried.

**Score of candidate k of sheet s**, with the other sheets on their current picks:

    value = evidence_k  x  new_share_k  x  scale_fit_k

- `evidence_k = sqrt(2 x step 3 score)`. Step 3's score is half the sum of the agreement table over the accepted
  matches. For n matches that all agree it is about n²/2, so its square root counts matches that agree. This count
  adds up over ground: split a sheet in two and the counts add, which the score itself does not do. That is why it
  can be multiplied by a share of area. It ranks a sheet's candidates exactly as step 3 does (the square root keeps
  the order).
- `new_share_k = 1 - area(footprint_k ∩ union of the other picks' footprints) / area(footprint_k)`. The footprint
  is the kept area (`inputs.frame_cut`), as a polygon simplified by 2 px, carried to the map by the candidate's
  similarity (`pl`), not its TPS. A TPS through the matches extrapolates from wherever the matches are, and Lake
  Merced's matches all sit in one strip. A sheet's evidence is taken as spread evenly over its kept area, so the
  product is "evidence on the ground nobody else draws". Neighbouring strips cost a right candidate and its
  near-right rivals about the same share. A candidate laid over its neighbours loses most of its evidence.
- `scale_fit_k` is the probability that the candidate's G comes from the series and not from "anything". It is a
  two-part mixture on log G:
  - The series part is a Gaussian. Its mean and standard deviation are those of log G at the other sheets' current
    picks, leaving this sheet out (measured on 1921: SD 0.011-0.014).
  - The "anything" part is uniform over the range of log G that all the series' candidates span (1921: density
    0.664).
  - The series share π is fitted by EM over every candidate of the series (1921: 0.29).
  - On 1921 the right candidates get 0.59-0.95. A candidate at 2.2 x G gets about 10⁻⁸⁰⁰.
  - A sheet with fewer than two other picks, or whose other picks have SD 0, gets no scale evidence (`scale_fit = 1`).

**Picking together.** Start from step 3's picks. In each pass, refit the scale term from the current picks. Then each
sheet in turn, in name order, takes the candidate with the highest value against the others' current picks (a tie
goes to step 3's order). Repeat until no sheet changes. A cap of 50 passes (engineering) only stops a loop that
never settles. The number of passes is reported: 1921 settles in 2. This is the same scheme `repick.py` used, which
the owner approved. Maximising the sum over the whole series gave the same picks (m5) but is slower, so it is not
used.

## Part 2: seam alignment

Approaches considered:

- **A. Average the two sheets' warps across the overlap** (blend the pictures). Rejected: it changes what the
  pictures show and does not move either sheet's placement.
- **B. Chosen: tie points.** Shared crossings become extra control points for each sheet that did not match them
  to today's map.

**Finding shared crossings.** For each pair of sheets whose Part 1 footprints overlap:
- Take each sheet's scan crossings that its Part 1 placement puts inside the overlap, in feet on the map.
- Match the two sets with `eigen.match`, with no turn, scale or shift between them (identity placement). Candidates
  are within 4 broad spreads, agreement is within 3√2 x core, and both spreads come from the measured allowance
  table (core 10.2 ft at 858 ft up to 29.7 ft at 8,101 ft).
- Same machinery and spreads as step 3. No new number.

**Kinds of shared crossing:**
- same today: both sheets matched it to the same crossing of today's map
- different today: both matched it, to different crossings of today's map
- one today: one sheet matched it
- neither: no counterpart today

**Where a shared crossing goes** (the print decides, today's map is a prior):
- Each sheet gives an estimate of where the crossing is, with a spread:
  - A sheet that matched it to today's crossing `a` says: at `a`, spread = core of a well-drawn crossing (10.2 ft,
    the table's first cell; run_series' `core`).
  - A sheet that did not match it says: where its placement puts it, spread = `core(r)`, where r is the distance in
    ft to that sheet's nearest control point. Paper bending grows with distance from what pins the sheet.
- The target is the mean of the estimates, weighted by inverse variance.
- With "neither", two printed positions are combined and today's map has no say, so the print decides. Where both
  spreads are equal (all but 5 of 231 on 1921) the target is the plain midpoint.
- With "one today", today's crossing enters as one estimate with its own spread. It is a prior, not an override. On
  1921 its spread equals the other sheet's in 57 of 58 ties, so today's crossing gets half the say.
- A crossing that ties with two or more sheets gets one target: the mean of its ties' targets.

**Entering the control points.** Each sheet gets one new control point (`GCP`, source "auto") per shared crossing
that the sheet did not match to today's map, at the target. The TPS is refit with `config.TPS_SMOOTHING`. "Same
today" and "different today" crossings add nothing: both sheets are already pinned there. "Different today" ones
are counted and reported for the owner.

Areas already pinned stay put because of the TPS fit: the refit keeps passing close to each sheet's existing control
points. The weights do not do this on 1921 (see "Weights on 1921" in the Results): the allowance table's first cell is
at 858 ft, nearly every tied crossing is closer than that to its sheet's nearest control point, and so both sheets'
spreads are the same number. The check measures how well the control points stay put: each sheet's control points'
distance from their own targets, before and after.

**Measured outputs:** distance apart of each shared crossing before (Part 1 placements) and after (Part 2), per kind
(median, 90th percentile, largest); tie points added per sheet; page centre against today's placement, check only.

## Outputs

- `data/place/street-fingerprint/placed_tiled/<series>/<sheet>/transform.json`: Part 1.
- `data/place/street-fingerprint/placed_agree/<series>/<sheet>/transform.json`: Part 1 + Part 2.
- `data/place/street-fingerprint/agree/<series>_agree.json`: the picks, every shared crossing, the numbers.
- `stitch.py` and `tiling.py` read `placed_agree`, then `placed_lines`, then `placed`. `stitch.py --kinds ... --tag
  ...` draws the Part 1 "before" picture.
- `seam_look.py` draws one sheet pair's shared crossings, before and after, over the stitched pictures.

The existing `placed/` and `placed_lines/` files are not touched. Lake Merced's Part 1 placement is its
`placed_lines` transform: `lines.py` ran from that same candidate. This holds only when the pick is step 3's own and
`placed/<sheet>/result.json` records the same step 3 score.

## Numbers and where they come from

| Number | Source |
|---|---|
| sqrt(2 x score) | derivation: score ≈ n²/2 for n agreeing matches |
| scale mixture μ, σ | the other sheets' picks, every pass |
| uniform density | range of all candidates' log G |
| π | EM over all candidates |
| core(r), broad(r) | the allowance table (`place_sheet.training_numbers()`, last band), as in step 3 |
| core of a well-drawn crossing | the table's smallest core, 10.2 ft |
| `config.TPS_SMOOTHING` = 0.1 | existing |
| `FP_CANDIDATES = 3` | existing; Lake Merced is right only with 3 |
| SIMPLIFY_PX = 2 | engineering; changes the area under 0.1% |
| MAX_PASSES = 50 | engineering stop; 1921 uses 2 |
| EM stop: change < 1e-9 or 200 rounds | engineering |
| seam picture: 500 ft margin, mark sizes | display only |

## Open questions for the owner

1. **G on other series.** G is consistent on 1921 (log MAD 0.006). Each series measures its own spread, so where G
   varies the term only gets weaker. But a sheet with a wrong frame cut would get a wrong G. Should another
   quantity be used on other series, or one checked per series first?
2. **"Neither" ties go to the inverse-variance midpoint.** Near control points the allowance table cannot tell the
   two sheets apart: its first cell is at 858 ft. So where both sheets are pinned close by, each moves half way.
   Is the midpoint right, or should one sheet lead?
3. **Shared crossings matched to different crossings of today's map** are only reported. Do they need a rule?
4. In the measurement, a few control points moved up to 30 ft, while the medians moved under 1.1 ft. Acceptable,
   or should tie points pull more weakly than today's crossings? That would need a per-point TPS smoothing that
   `SheetTransform` does not have yet.
5. **Scale term on a series with few placed sheets.** With only 2 or 3 other picks the spread of their log G is
   itself very uncertain, so the scale term can look sharper than the evidence allows (the reviewer's alternative is a
   Student-t predictive, which widens it for few sheets). 1921 has 13 others and is unaffected. Is that change wanted
   before a series with few sheets is placed?

## Results

Run on 1921, the 14 non-duplicate map sheets, cost $0. Source: `data/place/street-fingerprint/agree/1921_agree.json`
and its printout `agree/run_write.txt`. Today's placement is used here only as a check, never as an input.
The pick settled in 2 passes, and the series share pi is 0.29.

### The 14 sheets

"Next best" is the second-highest value and how far that candidate's centre is from today's placement. "Centre"
is the distance of the page centre from today's placement, after Part 1 then after Part 2 (check only). "Control
points" is the median distance of the sheet's own control points from their targets, before then after Part 2.

| Sheet (1921/...) | Picks (step 3 pick) | Value | Next best | Centre, Part 1 -> Part 2 | Tie points | Control points median, before -> after |
|---|---|---|---|---|---|---|
| 094142210 | 1 (1) | 152.3 | 124.7, cand. 3, 353 ft | 14 -> 14 ft | 11 | 8.65 -> 8.88 ft |
| 094149543 | 1 (1) | 429.0 | 386.4, cand. 2, 331 ft | 3 -> 3 ft | 1 | 5.54 -> 5.53 ft |
| 094156908 | 1 (1) | 198.1 | 139.9, cand. 2, 657 ft | 6 -> 6 ft | 4 | 5.62 -> 5.53 ft |
| 094204401 | 1 (1) | 75.2 | 2.4, cand. 2, 9,931 ft | 10 -> 9 ft | 38 | 4.17 -> 4.28 ft |
| 094212101 | 1 (1) | 228.4 | 0.5, cand. 7, 12,055 ft | 4 -> 4 ft | 44 | 3.64 -> 3.61 ft |
| 094219795 | 1 (1) | 196.4 | 107.8, cand. 2, 380 ft | 33 -> 33 ft | 35 | 12.20 -> 12.38 ft |
| 094254223 | 1 (1) | 230.6 | 119.3, cand. 2, 303 ft | 6 -> 6 ft | 31 | 8.53 -> 8.51 ft |
| 094308402 | 1 (1) | 150.0 | 62.6, cand. 3, 644 ft | 1 -> 1 ft | 10 | 8.18 -> 8.50 ft |
| 094317284 | 1 (1) | 134.4 | 75.2, cand. 2, 287 ft | 7 -> 7 ft | 88 | 9.87 -> 9.54 ft |
| 094325427 (Bayview) | 4 (1) | 70.1 | 53.2, cand. 3, 3,460 ft | 40 -> 41 ft | 62 | 11.47 -> 11.05 ft |
| 094333266 | 1 (1) | 193.3 | 80.1, cand. 2, 273 ft | 11 -> 11 ft | 79 | 10.79 -> 10.49 ft |
| 094348509 | 1 (1) | 183.5 | 65.9, cand. 2, 604 ft | 13 -> 14 ft | 52 | 11.81 -> 11.85 ft |
| 094355582 (Lake Merced) | 1 (1), lines reused | 21.5 | 6.1, cand. 8, 11,283 ft | 69 -> 68 ft | 8 | 11.61 -> 11.41 ft |
| 100525362 (Section 12) | 1 (1) | 266.3 | 74.2, cand. 4, 238 ft | 2 -> 2 ft | 41 | 10.18 -> 10.13 ft |

- Bayview: step 3 had it at candidate 1, 3,962 ft from today's placement (its `placed/` result; that is the TPS
  centre, while the 3,958 ft quoted earlier in this spec is the similarity centre measured while planning). The
  pick takes candidate 4, whose centre is 40 ft from today's placement.
- Lake Merced: picks candidate 1 and reuses its straight-line placement (`placed_lines`); centre 69 ft from today's
  placement after Part 1, 68 ft after Part 2. Its plain `placed/` result is 232 ft from today's placement, the
  `placed_lines` fit is the one that is 69.

### Seams: how far apart two sheets put the same printed crossing

Counts are over all 24 sheet pairs; 1,246 shared crossings in all.

| Kind | Count | Before: median / p90 / max | After: median / p90 / max |
|---|---|---|---|
| same today | 921 | 10.5 / 32.0 / 117.5 ft | 9.7 / 27.2 / 117.4 ft |
| different today | 36 | 22.9 / 62.5 / 106.4 ft | 21.0 / 54.9 / 106.7 ft |
| one today | 58 | 48.9 / 94.2 / 111.8 ft | 27.6 / 68.8 / 103.4 ft |
| neither | 231 | 30.0 / 64.5 / 114.8 ft | 14.3 / 40.7 / 100.9 ft |

The Glen Park / Sunnyside pair (1921/20180102094348509 with 1921/20180102100525362, the Section 12 sheet): 119
shared crossings, 19 of them "neither", median apart 9.4 ft before and 8.8 ft after, over all 119.
(Later finding: the pair behind the owner's Glen Park crop is 094219795 / 094348509, and this pair lies further
south-east; see Part C of `2026-11-27-leftovers-design.md`.)

The pair with the most "neither" ties is 1921/20180102094317284 with Bayview (094325427): 103 shared crossings, 39
"neither", median apart 35.5 ft before and 16.0 ft after.

### Weights on 1921

On 1921 the inverse-variance weights did nothing. Of the 231 "neither" ties, 226 give exactly half the weight to each
sheet, and so do 57 of the 58 "one today" ties; in the 57, today's crossing gets exactly half the say. Every weight
lies between 1/11.4^2 and 1/10.16^2. The cause: the allowance table's nearest cell for any distance under 858 ft is
its first, and nearly every tied crossing is closer than that to its sheet's nearest control point, so core(r) is
the same as the well-drawn core of 10.2 ft. So "neither" ties are plain midpoints. The control points staying put
comes from the TPS fit, not from the weights.

### Pictures (all under `pipeline/data/place/street-fingerprint/`)

- Part 1 + Part 2: `stitched/1921_stitched_lines.jpg` and `stitched/1921_stitched_lines_small.jpg`
- Part 1 only: `stitched/1921_stitched_lines_tiled.jpg`, `stitched/1921_stitched_lines_small_tiled.jpg`
- Step 3 only, Bayview in its wrong place: `stitched/1921_stitched_lines_step3.jpg`,
  `stitched/1921_stitched_lines_small_step3.jpg` (these show Lake Merced in its lines-refined placement, not its
  plain `placed/` one)
- Seams: `agree/1921_seam_20180102094348509_20180102100525362.jpg`,
  `agree/1921_seam_20180102094317284_20180102094325427.jpg`

Each stitched sidecar records every sheet's coarse warp grid error against the exact warp (`grid_error_px`, 2,000
sampled px a sheet). The largest `worst` in each, all on Section 12 (1921/20180102100525362):
`stitched/1921_stitched.json` (Part 1 + Part 2) 0.0696 page px; `stitched/1921_stitched_tiled.json` (Part 1 only)
0.0782 page px; `stitched/1921_stitched_step3.json` (step 3 only) 0.0782 page px.

### What was seen (by eye)

Looked at `stitched/1921_stitched_lines_small.jpg` and `..._small_step3.jpg` (about 1,800 px wide) and the two seam
pictures (about 2,000 px wide).

- Step 3 only: in the south-east, the Bayview sheet is out of place. Its dark blocks lie over the Potrero area and
  run beyond the bay edge, and the Hunters Point corner is covered by only a thin strip of the printed blocks.
- After Part 2: Bayview fills the south-east corner, the Hunters Point blocks reach the bay edge, and the Potrero
  area is no longer doubled. The Sunset and Richmond blocks line up with today's block lines (red). I saw no new
  seam, no stray line and no bent street. The grey-looking patches around Twin Peaks and the south-centre are where
  sheets overlap with hatched ink; they are in the step 3 picture too.
- (Later finding: this pair is not the one behind the owner's Glen Park crop, which is 094219795 / 094348509; see
  Part C of `2026-11-27-leftovers-design.md`.)
- Seam picture, Glen Park / Sunnyside: the crossings of the two sheets (orange and blue dots) already lie almost on
  top of each other. In the "after" half the streets look the same as before, with no street bent where tie points
  were added. At this size the orange offsets are only a few pixels and I cannot see the magenta joins, so the
  change is shown by the numbers above and not by this picture.
- Seam picture, 094317284 / Bayview: in the "before" half many yellow-ringed crossings (not on today's map) have
  an orange dot offset from the blue one; in the "after" half the orange dots are mostly hidden under the blue ones,
  and the dots follow the printed streets. No bent street seen at this size.

### Control points and the Part 1 centres

Control-point median distance from the target grew for five sheets: 094142210 (8.65 -> 8.88 ft), 094204401
(4.17 -> 4.28), 094219795 (12.20 -> 12.38), 094308402 (8.18 -> 8.50) and 094348509 (11.81 -> 11.85). All growths are
under 0.35 ft. The other nine fell or were level. Largest control-point distance grew on 094204401, 094219795,
094308402, 094317284, 094325427, 094333266, 094348509 and 100525362 (by 0.1-13.5 ft); the largest rise is 094348509,
148.8 -> 162.3 ft. This is a finding for the owner (open question 4), not a stop.

### Checks

| # | Check | Result |
|---|---|---|
| 1 | Every sheet picks candidate 1, except Bayview, candidate 4 | passed |
| 2 | Bayview centre 40 ft from today's, not 3,958 | passed (40 ft; 41 ft after Part 2) |
| 3 | Lake Merced candidate 1, lines reused, centre 68.7 ft | passed (69 ft in the printout) |
| 4 | The other 12: centre equals `placed/.../result.json` `centre_vs_today_ft` rounded | passed (14, 3, 6, 10, 4, 33, 6, 1, 7, 11, 13, 2 on both sides) |
| 5 | Median apart after is lower than before for "neither" and "one today" | passed (30.0 -> 14.3 and 48.9 -> 27.6 ft) |
| 6 | Control-point medians before and after | finding: the median grew on five sheets, each by under 0.35 ft; the largest distance grew on eight sheets, by up to 13.5 ft (see above) |
| 7 | By eye: no new seam, stray line or bent street | passed (see "What was seen") |
