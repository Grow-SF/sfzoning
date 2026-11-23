# Placement: the direction, and what this branch holds (2026-11-23)

Branch `placement-one-process`, cut from `main` (fe606d1). It carries only the parts of issue #69's work that serve
the direction below. The rest of that work is on `worktree-issue-69` and is not needed.

## The direction (the owner, 2026-11-23)

> "Overall this pipeline is unhinged. We have so many hand overrides, special cases, and everything is being treated
> like a special snowflake. When my explicit instruction was that there should be one command we run, everything just
> works but get that later."
>
> "What we want is this: for any given sheet in the entire pipeline, the entire set of scans, find its streets and
> block borders then warp the sheet and publish it. That will necessarily need, first, the input from the neat line
> detection and deletion."

For each sheet, the same way in every series:

1. **Frame (neat line) detection and removal.**
2. **Street and block finding.**
3. **Warping and stitching** ("I think it would be warping and stitching together").
4. **Publishing.**

One command for all of it comes later. No per-year paths, no hand overrides, no picked cut-offs where a probability
can be learned. Results are shown as the **scan warped onto today's map with the official lines thin on top**, never
as the map drawn onto the scan.

## Not decided: corner matching (the owner, 2026-11-23)

Issue #69 and the work on this branch read the owner's 11-19 words ("I don't understand why the warp process and the
control point finding process are different. They are the same process.") as "no corner matching". He did not say
that:

> "I DID NOT SAY DON'T DO CORNER MATCHING, DID I? I SAID IT DOESN'T NEED TO BE A SEPARATE STEP. YOU HAVE INFERRED A
> HARD REQUIREMENT WHERE NONE WAS STATED. I don't know if we need corner matching or not -- that should be informed
> by a proper design, experimentation, and measurement."

So: whether placement uses matched corners (as evidence inside one process, or not at all) is **open**, to be settled
by design, experiment and measurement. The results below show one route that works without them on the sheets
tried; they do not show that corners should not be used. `tests/test_place_constants.py` currently forbids `place/`
from reading the corner tracer's outputs: that test encodes the inferred requirement, not a decision of the owner's.

## Where each step stands (from the code; see `pipeline-trace-2026-11-23.md`)

1. **Frame removal: built, learned, run on every page** (`sfzmaps frame`, issue #71, on main). The old placement
   stages do not use it; `place/` reads its `erased.png`.
2. **Street and block finding: the gap.** Today it is the corner tracer (`linework.py`, `refine.py`): picked
   cut-offs, and it breaks on 1921's hatching. The learned street finder is draft PR #70. Asked whether #70's finder
   becomes the one finder for every sheet, with block numbers and street names used only to say where in the city a
   sheet sits, the owner answered: "probably." Treat it as the likely route, to be confirmed by trying it, not as
   settled.
3. **Warp: works, mostly learned** (`sfzmaps warp`, `sheetwarp/probabilistic.py`). Two things are missing: it needs a
   rough position to start from (today: corner-matched control points), and **the site publishes the cruder first
   warp, not this one.** Stitching exists (`stitch.py`) but reads the first warp; overlapping sheets are not fitted
   together.
4. **Publishing: exists,** reading the first warp's scans.

## What this branch holds

Code, all under `pipeline/src/sfzmaps/place/` unless noted, each with tests:

- **`start.py`, `sfzmaps place start`: the rough placement with no control points.** Scale, turn and position from
  the label reads (`labels.json`) and the printed lines on the frame-cut page. Nothing from the corner tracer.
- **`finefit.py`, `sfzmaps place fine`: the existing sheet warp's line fit run from that start with no control
  points.** `sheetwarp/probabilistic.py` has one small change so it accepts zero control points; with control points
  its results are byte-identical (hash test).
- **`measures.py`, `sfzmaps place measure | compare | marks-check`: the score.** How far the printed block boundaries
  are from today's lot lines, in feet, by cuts across today's streets; checked against 30 street crossings two people
  marked by hand (`inputs/2000-digital-zoning/crossing_marks.csv`).
- **`report.py`, `sfzmaps place report`:** every placement of a sheet scored the same way.
- **`look.py`, `sfzmaps place warped`: the warped-scan picture** the owner checks a placement by. Also the
  map-on-scan pictures (`overlay`, `street_offsets`), for debugging only: `street_offsets` rounds its points to whole
  pixels, which makes straight lines look wavy.
- **`m0.py`, `settings.py`, `sfzmaps place m0`:** the measured settings the start reads. Works on 2000; see below
  for 1921.
- `inputs.py`: the inputs both read. `build.py`: `place/` is left out of the build stages' code dependencies.

Notes: `docs/research/pipeline-trace-2026-11-23.md` (the pipeline traced from code: steps, per-year differences, hand
overrides, hard cut-offs) and `docs/research/alignment-2026-11-18/` (the measurements behind issue #69).

## What was measured

**2000 zoning, all 13 sheets** (rough placement, then the existing warp's line fit, no control points):

- Every sheet placed. The rough placement alone is a typical 12-17 ft from today's placement (p06 and p13 about
  31 ft). It takes 3-12 minutes a sheet and about 18 GB; the warp then takes 20-30 seconds.
- Block boundaries off the print, typical: 0.5-1.5 ft, against 1.0-2.1 ft for today's placement. On the same block
  sides it is closer on 12 sheets and level on one (p11); at most 1.2% of sides lost.
- Hand-marked crossings (p05, p11, p13): a tie with today's placement.
- It bends straight print a little more on 11 of 13 sheets (p05: 1.46 ft against 0.93 ft).
- Caution: the warp optimises nearly what the score reads, so the hand marks and the warped-scan pictures are the
  fairer check.

**1921, two sheets tried:**

- Both were first **refused** by a rule then in `start.py` (refuse when over half the block-number reads fall
  outside their own block; since deleted). On 1921 about three quarters fall outside, on the plain sheet and the hatched one alike;
  the cause is not known. The remaining quarter agree on the right scale and turn.
- With that rule switched off: **Section 2** (20180102094149543, mostly plain
  blocks) placed a typical 12 ft from today's, the warp ran in 20 s, and the warped scan lines up with the official
  block lines about as well as today's placement. **Section 12** (20180102100525362, heavily hatched) placed a typical
  13 ft from today's; its rough placement took 40 minutes (a large page at 2.7 ft/px with about 800 reads); the warp
  ran in 24 s. In the crops looked at, the hatched blocks' edges land on the official lines about as well as today's
  placement, so hatching did not break the warp there. Only two crops were looked at, and no score was run.
- `sfzmaps place m0 1921` gave unusable settings (line spread 124 px against 1.2 on 2000; a negative correlation
  length), on plain sheets as well as hatched ones. The test used the 2000 map's settings instead.

## Open, in the order they block

1. **Done: the "over half the reads disagree" refusal is deleted** (the owner, 2026-11-23: "your refuse rule needs
   to go. delete it."). The share of block reads left misread is still reported in each start's info; it decides
   nothing.
2. **1921's printed block numbers are not today's block numbers.** Looked at on Section 2 (the reads drawn on the
   warped scan beside the official numbers): the reads are right, but the map uses an older numbering. Printed 340
   sits in official block 0540, 341 in 0541, 350 in 0520, 400 in 0490; the offset changes from row to row. Of 207
   block-number reads, 39 land in the block of that number, 123 in another block, 45 match no block. So on 1921 a
   printed block number cannot be matched to today's block of the same number; street names can still be used. This
   is why the refusal rule fires. Whether 1929-1948 use the old numbering too has not been looked at.
3. **The settings measurement fails on 1921.** It measures from today's placement of the series. Either one set of
   settings learned on 2000 serves every year, or it is measured another way.
4. **Step 2 itself:** the street finder from #70 is "probably" the one finder (the owner); try it and show him.
5. **Hatched sheets:** Section 12 looked right in two crops; look at the whole sheet and the other hatched sheets
   before relying on it. The rough placement's 40 minutes on that sheet is too slow.
6. **The site publishes the first warp.** The sheet warp's scans must become what is stitched and published.
7. **The rough placement depends on label reads from the paid reader** (saved answers). A later map would need its
   own reader.
8. **One command.**

## Dropped, and why

A new fit meant to replace the warp (a field model fitted to the ink and the reads together) was built on
`worktree-issue-69` (`place/field.py`, `evidence.py`, `fit.py`). Nobody asked for it: issue #69 and the first design
kept the warp. On 2000 p05 it ran over three hours without settling, left the bottom block rows about 40 ft off, and
pulled block lines onto thick zoning lines. It is not on this branch.
