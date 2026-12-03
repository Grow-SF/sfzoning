# The frame as one joint decision: design

Date: 2026-12-02. Status: the owner said to proceed through design, plan and building (2026-12-02), after the
conversation summarised under "Owner decisions". Replaces the second draft written in the session that found the
problem. Background measurements: `frame-facts.md` and `debug-frame-1964-p05.md` of that session (local, not in git;
their binding content is restated here).

## Why

The frame detector (`pipeline/src/sfzmaps/frame/`, stages `frame-model` and `frame`) decides which part of a scanned
page is the printed map. On 1964's zoning sheet 4 (`1964/20180102105639444-p05`) it keeps 50% of the page: a
rectangle tilted 2.5 degrees that stops in the printed ocean, with a 14 px slit and a rounded corner. The same sheet in
1960, 1968, 1972 and 1975 is cut correctly (72-75% kept). Root cause, confirmed by replay:

1. One printed line inside the map (the line between sheet 4 and the "SEE SHEET 3" strip) reads 22.5% "outside".
2. The learned long-line curve (`learned.apply`, `sigmoid(a + b logit(reading) + g ln(length))`) turns that into 93%
   "frame". Its cut value then cancels the map ink of the whole ocean band.
3. The staged outline search (`shape.decide`) fixes the angle and rough offsets first, then notches, then refits
   inside that basin. It picked a tilted rectangle by 0.03% and every later stage built on it: the slit is a notch
   along the same line (gain 12,956 over the typed price 10,000), the corner is a fillet at `ARC_MAX`, the bows and
   tilts sit at `BOW_MAX` and `TILT_MAX`.

With only that line's chance set to its raw reading (0.222) the same code cuts the full upright frame with no slit.

The owner: "it seems like a cut was picked on one side and then the consequences of that bad choice cascaded onto
other sides". And on the curve: "A learned rule huh. Not a mixture of probabilities like I've repeatedly told you to
do?"

## Owner decisions this design follows (2026-12-02)

- Approach A: the four sides chosen together, by probability, each side a printed line or the page's own edge.
- Finding "the most likely frame cut" means scoring the possible frames and taking the best; no end-to-end network
  that outputs a frame (51 labels are too few, and it could not guarantee a side lies on a printed line). "ok fine".
- Notches (ruled boxes at the margin) and removed label boxes are folded into the same decision: the typed prices
  `lam_notch = 1e4`, `beta = 3`, `lam_block = 1e3` (`run.PARAMS`) go. "ok fold them in".
- More notch labels, hand-drawn by Claude: "yes, you hand draw a few". See "New labels".

Standing rules (owner, repeated): no thresholds, penalties, windows or limits typed by hand, anything numeric is
learned or measured from the training frames; one method for every map, no per-series code path; probabilities with
measured spreads, correlated evidence never multiplied as if independent; the test frames never fit or choose
anything; a side is a printed line or the page edge, blank paper never moves a side; pictures for his eye before
anything is built on a result; deterministic and near instant per page; $0.

## Goals

1. The whole cut (four sides, their notches, the corner arcs, the removed label boxes) is chosen in one decision by
   probability. Nothing is fixed before the rest is weighed.
2. Each piece of evidence enters as a measured likelihood ratio from the hand-drawn frames, with one learned weight
   per kind that discounts evidence the other kinds already carry.
3. No typed price, threshold, window or limit in the decision. Computational settings (grid steps, float precision)
   are allowed only where they cannot change the answer, and are named as such.
4. Each page records the probability of its chosen cut, and of each side, so the least certain pages can be listed.
5. 1964 sheet 4 is cut on its printed frame (about 71-73% kept, no slit), and the four long map lines that the
   present curve rates as frame (training 1935 p13 rule 1293; test 1935 p12 rules 157 and 259; test 1948/6a rule 1)
   do not become sides or notches.

## Non-goals

- The model that reads the page (frozen DINOv2 features, the layout heads, the temperature) keeps its form. Its heads
  are refitted by the `frame-model` stage only because the training labels grow (see "New labels").
- How straight printed lines are found (`rules.rule_labels`, `RUN`, `ACROSS`, its angle family, which still reads
  `ANGLE_MAX` for the angles it tries). Listed in issue 72, not changed here.
- Sheets of one year informing each other (approach C).
- Inset sheets with several map panels, coastal-zone sheets, and the other open items of issue 72.
- Rebuilding stages after `frame` (placement, warp, tiles). The owner batches rebuilds.

## Anti-goals (a build that does any of these has failed even if 1964 sheet 4 comes out right)

- A typed threshold, penalty, price, window, bound or "widened by" factor anywhere in the decision of the cut.
- A code path or number that depends on series or year.
- A side, notch edge or box edge placed on blank paper.
- Correlated evidence multiplied as if independent.
- The 24 test frames used to fit a number, choose a variant, or decide anything.
- Any step that fixes a side, the turn, a notch or a box before the others are weighed.
- A candidate dropped by a typed rule rather than by an exact bound.

## The design

Words used below: a **side** is top, bottom, left or right in scan coordinates; the **horizontal family** and
**vertical family** are `rules.rule_labels`' two kinds of straight piece; `n_h`, `n_v` are the numbers of lines in
each family on a page.

### 1. Lines

The straight pieces `rules.rule_labels` finds are joined into **lines** (a printed rule broken by crossings or wear is
one thing, amendment 5). Two pieces of one family are one line when that is more probable than not, by measured
likelihoods: "one line" is scored by the residual of the pieces' ink about one fitted line with a bow (a quadratic),
under the scatter of printed rule ink about its own fit, measured on the pieces that lie along labelled frame sides
(several pieces per side are common: 1935 p07's bottom is 8); "two lines" by two separate fits; the prior share of
each is counted on the same training pages. Even odds decides, as for every other choice (`decide.py`'s even costs,
an owner decision). The gap between pieces is not part of joining; it is scored as coverage (section 3).

Every line keeps: its fitted position, direction and bow, the stretches its pieces cover, and its **reading**, the
ink-weighted mean of the model's chance of "outside or block". For training pages readings are always held-out ones
(from the heads of the fold that did not see the page).

### 2. The cut and its parts

A **cut** is:

- **four sides**, each either a line of the matching family or the **page edge**. The top and bottom come from the
  horizontal family, top above bottom; left and right from the vertical family, left of right.
- per corner, at most one **corner notch**: a ruled box in that corner, its two inner edges a horizontal and a
  vertical line, its outer edges the two sides (two notches in one corner would overlap).
- per side, any number of non-overlapping **mid-side notches**: a ruled box at that side, its three inner edges lines.
- per corner, an **arc** radius, zero included (corner ornaments, label rule 2). Candidate radii are every whole
  pixel from zero to the corner's shorter side (a computational grid).
- **removed boxes**. Candidates come from the model, as today: each 8-connected piece of ink-weighted pixels where the
  model's "block" chance beats both "map" and "outside" (even odds) is one candidate place, with no minimum size
  (`BLOCK_MIN_PX` goes; a speck's score is negligible and is dropped by the float bound of section 5). Each place
  offers two shapes: the rectangle on the lines around it (four lines meeting) and today's ellipse fit
  (`blocks._ellipse_on`), searched over the whole page rather than a bounded crop (`CROP_MARGIN` and the block bounds
  go). Places do not overlap, so each place is removed with one of its shapes or not at all, independently of the
  other places. A box is removable only if it lies wholly inside the four sides; at the margin a box is a notch.

The kept region is inside the four sides, less notches, arcs and removed boxes. Each side is then slid onto paper
between its rule and the first map ink by `paper.on_paper`, with the slide's tilt taken from the line (no
`TILT_MAX`) and no `NOTCH_MIN_PX`.

### 3. The probability of a cut

`log P(cut | page) = sum_k w_k * S_k(cut) - log Z(page)`, normalised over all cuts the page allows.

Each score `S_k` is a sum, over the parts of the cut, of **measured log likelihood ratios**: the log of how likely
the observed value is for a labelled part of that kind, over how likely it is for the candidates of that kind on the
training pages that are not in the labelled cut (what the decision must reject). The families are stated per kind
below; each is fitted on the training pages only. The weights `w_k` are learned (section 4); a weight near 1 says that
kind is independent of the others, less than 1 that part of it is already carried by another kind.

1. **Ink.** `sum over kept px of ink x (P(map) - P(outside or block))` (`geometry.cost_field`, even costs). Every ink
   pixel counts, on a line or not, so the coast and lettering in an ocean band keep it; blank paper counts nothing.
   Chances: ink on no line takes the existing ink curve; **ink on a line takes the line's calibrated reading**, a
   logistic curve in `logit(reading)` alone, fitted on the training lines' held-out readings against whether the
   line is outside the labelled cut. The length term of today's long-line curve, which turned the 1964 line's 0.225
   into 0.93, goes. Written to `outside_prob.npz` and used by the `maps > 1` path as today.
2. **Reading**, per side line, notch edge and box edge: a Gaussian on `logit(reading)` for labelled parts of that
   role against the same for rejected candidates.
3. **Coverage**, per side line: the length of the line between its two neighbouring sides that its pieces do not
   cover, in px. Family: exponential (labelled sides: p5 coverage 0.96, so short uncovered lengths; rejected lines:
   long). Because the exponential's log is linear in length, and the uncovered length between the two corners is the
   uncovered length beyond one corner minus that beyond the other, this term splits into one part per corner. Next to
   a page-edge side the corner is where the line meets the page edge. The same for notch and box edges between their
   corners.
4. **Corner meeting**, per corner of two line sides, of a notch or of a box: how far apart the two lines' nearest ink
   ends are, in px. Family: exponential, as above.
5. **Squareness**, per corner: the angle between the two lines meeting there, about a right angle. Gaussian. Opposite
   sides are not scored separately: four square corners make them parallel. A notch's or box's edges are scored
   against the frame's direction, the mean direction of the top and bottom lines (the page's when both are edges).
6. **Counts and sizes.** The number of page-edge sides per page (a measured distribution over 0-4, scored once per
   page, so the sides of one page are not multiplied as independent); notches and boxes per page, Poisson with the
   measured rate (log-linear in the count, so it adds one term per notch or box); arc radius (a measured mixture with
   a mass at zero), notch and box sizes (log-normal). Page-edge sides carry no reading, coverage or squareness term.

Squareness and reading terms are Gaussian on a transformed scale; where a kind shows two clusters (for example arc
radius: none, or an ornament), a Gaussian mixture whose count is chosen by held-out likelihood on the training pages.
No bandwidth or count is typed.

### 4. Learning the weights

On every training page the **labelled cut** is defined after the slide onto paper: the candidate cuts whose kept
region disagrees least with the hand-drawn outline and remove polygons, counting disagreement in ink pixels (a side
rule's ink counts: the label puts the rule outside, and so does a cut with that side on the rule). Exact ties (cuts
that differ only over blank paper, such as an arc radius or a notch over an empty margin) are all labelled: the fit
maximises `log` of their summed probability, so no tie is broken by hand. A labelled part that has no candidate (the
15 px strip on 1948/8 is too narrow for its ends to be found as lines) simply is not in the best candidate cut; such
pages are listed in the report, not dropped.

The weights `w` maximise the sum over training pages of that log probability, which needs `Z` per page (section 5).
The fit is reported leave-one-sheet-out; the shipped weights are fitted on all training pages. Weights, fitted
families and what they were fitted on go into the frame `model.json`. A kind is removed only if leaving it out does
not lower the held-out likelihood on the training pages.

### 5. The decision, exactly

Every term above depends on the top and bottom together with at most one of left or right, never on left and right
together (opposite-side parallelism and the readings-alike term of the second draft are dropped for this reason, and
because four square corners already imply the first). So, for each top-and-bottom pair (`n_h^2` of them):

- the left side's choices and the right side's are independent except through removed boxes and mid-side notches on
  the top and bottom, which must lie between them;
- `Z` for that pair is the left sum times the right sum, where removed boxes and top/bottom notches enter by cells:
  sorting the vertical lines by where they cross each box, a box is inside for the lefts before it and the rights
  after it, so the left-right plane falls into at most `(B+1)^2` cells of constant box factor (`B` box places) and
  each cell is a product of prefix sums;
- corner notches belong to their corner's two sides; left and right mid-side notches to their side and the
  enumerated top and bottom; mid-side notches along one side are summed by a pass along the side, since they cannot
  overlap.

The most probable cut is the same computation with max in place of sum. Cost about `n_h^2 x n_v` per page plus the
notch and box work. A candidate part may be skipped only when an upper bound on everything it could add to `Z` is
below float precision of `Z` (`2^-52` relative): a computational setting that cannot change the answer. Lines that
cross inside a box, which break the sorting, are handled by exact enumeration of those lines. The builder measures
`n_h`, `n_v`, `B` and the time per page on every training page first and reports them; if exact and near instant
cannot both be had, the builder stops and reports.

The turn of the frame is the mean direction of the line sides. `ANGLE_MAX`, `BOW_MAX`, `TILT_MAX`, `ARC_MAX`, `REACH`,
`NOTCH_SPAN_MAX`, `NOTCH_ANGLE`, `NOTCH_REACH`, `NOTCH_CAP`, `NOTCH_MIN_PX`, `STRIP`, `WIDEN`, the block bounds,
`BLOCK_MIN_PX`, `CROP_MARGIN`, `FRAME_ANGLES`, `run.PARAMS`, the two starts, the refit and every search window leave
the decision. `ANGLE_MAX` stays only inside `rules.py` (non-goal).

### 6. What is written per page

The cut, as today's files (`outside.png`, `outline.json`, `erased.png`, `outside_prob.npz`), plus in `pages.json`
the probability of the chosen cut and of each side's choice. No threshold is applied to them.

### 7. Settled points (the builder check of 2026-12-02 and the coordinator's calls)

- The "SEE SHEET 3" strip on 1964 sheet 4 is map, not a ruled margin box: the owner looked at all 78 zoning cuts on
  2026-12-02 and found only 1964 sheet 4 wrong, and the other years' sheet 4 keep that strip. Goal 5 rests on that.
- Exact search and exact `Z` are required; there is no approximate fallback. If they cannot be had, stop and report.
- Removed boxes may not overlap (one per candidate place); notches may not overlap.
- The line-reading calibration replaces the long-line curve everywhere its output was used.
## New labels

Margin boxes are rare in the labels (on the 51 training pages: 1980-1990-zoning p01, the corner insets of 1960/1 and
1975 p02, a strip on 1948/8; none on the test pages). Claude hand-draws, by the label rules in
`pipeline/inputs/frame-labels/README.md`, with `scripts/frame_label_tool.py`:

- training: `1964/20180102105639444-p02`, `1968/20180102110513967-p02`, `1972/20180102113004574-p01` (sheet 1's
  "ZONING MAP INDEX" inset);
- test: `1980/20180102115319417-p02` (the same kind of inset, 1980's layout) and `1948/5a`. On 1948/5a the strips
  a survey took for margin boxes turned out to be map (a row of blocks and the ocean), so its label has no notch but
  a legend block and a SECTION badge to remove; today's cut puts three false notches there, so it tests that none
  are cut.

A printed layout shared by training and test pages (the sheet-1 inset) makes that test page not fully independent;
this is said wherever its score is reported. The owner sees each label drawn on its scan before it is used.
Adding training labels means the `frame-model` stage refits the heads (GPU), so every page's readings move slightly.

## How it is checked

Synthetic cases, one failure kind each, numbers drawn from the measured spreads:

1. A line inside the map with a frame-like reading that stops short of both neighbours (the 1964 case): not a side.
2. One true side reading low while the other three read high: still chosen.
3. A page with no frame: four page edges.
4. A thick bar with a thin rule inside it: the thin rule is the side.
5. A wide blank band with a little map ink in it between the frame rule and the map: the side is on the rule.
6. A map line from page edge to page edge on a frameless page (the 1948/6a case): the page edges are chosen.
7. A ruled box in a corner against the frame: a corner notch on its two inner lines.
8. Two parallel street lines near the margin crossed by two streets (a box-like grid of map lines): no notch.
9. A ruled legend box mid-map: removed; an unruled cluster of lettering read as "block": an ellipse only if the
   model's reading supports it.

Real pages:

- 1964 sheet 4: four sides on the printed frame, no slit.
- The four long map lines listed in goal 5: not sides, not notch edges.
- Training pages held out one at a time, and the 24 test pages: per side, whether the chosen side is the labelled
  one; per notch and box, found or not; and today's scores beside the new (frame ink left, map ink cut, label-box ink
  left). Reported, never used to choose.
- For the owner's eye before anything is built on it: per series, today's cut beside the new one on every page,
  thick bright outlines, notches and boxes drawn, under 8,000 px a side, captioned "RESULT, not a training image";
  and the list of pages by the probability of their chosen cut, least certain first.

## What runs

On this branch only: `frame-model` (heads and weights; GPU, one process at a time) and `frame` for the series `main`
places, plus `sfzmaps frame --predict-only --series S` for the pictures of the other series, all with
`SFZMAPS_MAX_USD=0`. No `edition-*` or `period-*` stage. Nothing after `frame` is rebuilt until the owner says so.
The branch gets its own pull request only on the owner's word.

## Known remainder

- `rules.py`'s own trial settings and angle family (issue 72).
- A frame side not found as a straight line (one known: test 1929 p14 left, a broken stroke at the scan edge): that
  side gets the page edge.
- The model's chance on blank paper is uncalibrated; this design does not use it.

## Approaches considered

- **A, one joint choice among printed lines (chosen).** As above.
- **B, keep the staged search and replace only the long-line curve.** Rejected: stages still cannot revisit, sides
  still float on blank paper, the typed limits remain.
- **C, A plus sheets of one year informing each other.** Left out: frames of 1921-1948 are drawn per section (the
  11-19 failure), 14 series have one labelled sheet. Can be added later.
- Within A, **multiplying measured spreads line by line** (the first draft) was dropped: thousands of correlated line
  terms multiplied as independent. **Learning the probability of a whole cut directly with raw quantities** (the
  second draft) was changed into measured likelihood ratios with learned weights, so that every term is a measured
  probability and each weight is readable.
