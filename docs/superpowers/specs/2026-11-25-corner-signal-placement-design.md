# Corner-signal placement: design (2026-11-25)

> **Superseded** by `2026-11-25-crossing-placement-design.md` (the owner, 2026-11-25: match every street crossing to
> today's or a retired street; the precision must follow the paper's bending).

Branch `placement-one-process`. The owner's design, from the conversation of 2026-11-25; my wording, his decisions.

## What the owner asked for

- Place each sheet from the corners the street-and-block finder (PR #76) gives, **all at once: no rough placement
  first.** Either by fingerprinting places on today's map and matching the scan's corners to them, or by something
  proposed to him.
- **The signal is in places, not in single blocks.** "A block outline is basically by definition the same as
  corners." "Most of the Sunset is near zero signal, but the parts at some intersections are high signal. And you're
  never placing small sections without signal."
- Report how good the new placement is. **Do not measure the old placement** ("I know it's off").
- Sheets: the 8 the finder has read (1921 `094142210`, `094149543`, `094348509`, `100525362`; 1960 `1`, `7`; 2000
  zoning p07, p08).

Dropped after the red team (not to be revived without him): the whole-sheet Fourier match (it cannot find scale and
turn when a sheet is a small piece of the city, so it needs a rough placement, and it gives no control points);
matching whole block outlines (no more signal than their corners).

## The method

1. **Corners.** Today's: the block corners of today's lots, exactly the points corner matching uses
   (`datasf.block_corners`), in feet. The scan's: the good corners in the finder's blocks file, in page px. Each corner
   also carries the directions of its two block sides.
2. **Patterns.** A pattern is a pair of nearby corners (the *base*: it fixes scale, turn and position) plus every
   corner within a set multiple of the base's length, written in the base's own frame. The same on the scan and on
   today's map, so a scan pattern and a today pattern can be compared without knowing the sheet's scale.
3. **Match chance.** A scan pattern against a today pattern: each of today's corners is either found on the scan
   (within the measured position and direction spreads) or missed (the measured miss rate); each scan corner not
   explained is an extra (the measured extra rate). The result is a log likelihood ratio against "unrelated".
4. **Signal.** For a scan pattern, the chance it sits at each of today's places is its match chance there over the
   sum over the whole city. A Sunset pattern matches thousands of places, so each gets almost nothing; a pattern at an
   odd intersection matches one. The **signal map** is the same sum made with today's map against itself: per place,
   the chance a perfect scan of it would be placed there. It is pictured first.
5. **Vote.** Every scan pattern votes for the placement (scale, turn, where the scan's centre lands) each match
   implies, weighted by that chance. Each vote has its own spread, widened by the measured paper stretch (local scale
   and turn vary across a sheet). The winner is the densest vote; the runner-up is the densest separate peak. Both
   are reported.
6. **Control points.** The corner pairs of the votes that belong to the winner (more likely under the winner than
   under the background) are the control points. A smooth placement is fitted through them, every other scan corner
   is labelled as corner matching labels it (outlier / no equivalent), and the existing steps run unchanged from
   there: real-change classification, the pipeline's own check, the first warp image, and `sfzmaps warp`.

## Design calls, in plain terms

1. **The spreads are measured on 2000 zoning p08**, from #76's trial (finder corners matched by today's corner
   matching): how far a finder corner sits from today's corner, how often corners are missed or extra, how much
   local scale and turn vary across the sheet. One set, applied to every year. Simpler option beside it: none
   that avoids a reference; hand-marking corners is the costlier one. p08 is then a training sheet; the other 7 are
   held out.
2. **Pattern size is measured, not picked:** the signal map and the vote on p08 at 2, 4 and 8 base lengths; the
   size that places p08 right with the widest margin is used everywhere.
3. **Each corner bases a pattern with its 4 nearest corners.** A limit on work, not a tuned value; flagged.
4. **No corner matching after the vote.** Control points come from the vote only; the warp's line fit does the rest.
   Added machinery would be running the old refine from the winner; not proposed.
5. **The pipeline's run gets one option, `--placer corners`,** that replaces its rough placement and refine with one
   step. Without the option nothing changes.

## What is reported

Per sheet: placed or not by the pipeline's own check; distance of the printed block boundaries from today's, in feet,
by cuts across today's streets (`sfzmaps place measure`, median and 90th percentile), with the count of sides
measured; the winner's density against the runner-up's; the count of control points; the warped scan (scan warped onto
today's map, today's lines thin on top). The old placement is not measured.
