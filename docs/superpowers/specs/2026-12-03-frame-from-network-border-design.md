# The frame from the network's border: design

Date: 2026-12-03 (replaces the 2026-12-02 joint-search design on this branch). Status: approved by the owner on
2026-12-03 ("Proceed. Looks great.") after a quick try on six pages; this document writes that method down.
Background measurements are restated here and remade by `pipeline/scripts/frame_border_measure.py` and
`pipeline/scripts/frame_rule_readings.py`.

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

## Owner decisions this design follows

- 2026-12-02: approach A, the frame's sides chosen together by probability, each a printed line or the page edge.
  Notches folded into the frame decision; the typed prices `lam_notch = 1e4` and `beta = 3` go. Claude hand-draws more
  notch labels ("yes, you hand draw a few").
- 2026-12-03, after the exact joint search blew up: "The frame borders are at the edges of the paper, except on the
  bottom of the page, where it sits above a bottom legend. The edges ... form a box, more or less, except for an
  occasional legend box in a corner." "Detecting and removing the compass rose is a very different thing than
  detecting and removing the frame." "The frame of a map is always rectangular. On some maps you have rounded or
  filleted corners."
- 2026-12-03: "shouldn't the first step be using your neural network to determine what is frame and what is not frame
  and then, starting from that border, drawing a straight line?" Tried on six pages; "Proceed. Looks great. Will it
  handle filleted corners though" (section 4 answers it).

Standing rules: no thresholds, penalties, windows or limits typed by hand in the frame decision, anything numeric
learned or measured from the training frames; one method for every map, no per-series code path; probabilities with
measured spreads; the test frames never fit or choose anything; a side is a printed line or the page edge, blank
paper never moves a side; pictures for the owner's eye before anything is built on a result; deterministic and fast
per page; $0.

## Goals

1. Every page's frame cut comes from the network's border turned into straight printed lines: one rectangle, each
   side on a printed rule or the page edge, each corner square, a legend box or a fillet.
2. 1964 sheet 4 is cut on its printed frame (about 72-73% kept, upright, no slit); the long map lines that today's
   curve rates as frame (training 1935 p13; test 1935 p12 twice; test 1948/6a) do not become sides.
3. Every number in the frame decision is measured on the training frames; each page records how certain each side
   and corner is.
4. Faster than today's decision (17-23 s on the largest pages; the quick try took 4-6 s).

## Non-goals

- The network (DINOv2 features, layout heads, temperature) keeps its form; its heads are refitted only because the
  training labels grow.
- `rules.py` (the straight-rule finder) is unchanged.
- Removed blocks (compass roses, badges, floating legends): today's step, unchanged; their own work comes next.
- Pages with several maps (inset sheets), coastal-zone sheets, the other open items of issue 72.
- Rebuilding stages after `frame`; the owner batches rebuilds.

## Anti-goals

- A typed threshold, window, bound or "widened by" factor in the frame decision.
- A code path or number that depends on series or year.
- A side or corner edge placed on blank paper.
- The test frames used to fit or choose anything.
- Searching over angles, or nudging a rectangle to lower a cost.

## The design: start from the network, then draw straight lines (owner, 2026-12-03)

The frame of a map is one rectangle near the paper's edges (the bottom side may sit above a bottom legend), with
square, filleted, or occasionally legend-box corners. The network already says, patch by patch, what is outside. So
the decision starts from the network's own border and turns it into straight printed lines. Nothing is searched over
angles, and nothing is dropped onto the page and nudged.

### 1. The network's border

The chances are the network's calibrated chances as today (`run.chances`, the temperature), **without** the learned
long-line curve. A pixel is outside where `P(outside or block) > P(map)` (even odds, the owner's cost decision). The
kept region is the largest connected map region; its boundary points are the **border**. For training pages the
chances are always the held-out ones (heads of the fold that did not see the page).

### 2. One rectangle fitted to the border

One rectangle (one shared tilt, four offsets) is fitted to the border points. Each border point is either **on a
side** (offset from that side spread as measured, section 6) or **elsewhere** (a corner piece, a wobble over blank
paper: uniform over the page); the share of each is estimated per page by EM. So corner pieces and wobbles do not pull
the sides, and no cut-off ("3 sd") is typed. The tilt comes out of the fit.

### 3. Each side onto a printed rule or the page edge

For each side, the candidates are the straight rule pieces of the matching family (`rules.rule_labels`; pieces lying
on one line pool their coverage) and the page edge. A rule's score is the measured likelihood of its offset from the
fitted side (section 6) times how much of the side's length its ink covers; the page edge's score is its measured
prior share times the same likelihood. The best candidate wins and its posterior share is kept as that side's
certainty. Where a double rule leaves two candidates nearly tied, the one nearer the map wins (label rule 1: the edge
lies between the innermost rule and the first map ink).

The side is then the chosen rule's **inner edge** (toward the map), fitted from that rule's own ink as a straight
line with a bow, so it follows the printed rule. A page-edge side follows the page edge. No `TILT_MAX`, `BOW_MAX`,
`REACH` or slide window: the printed rule decides.

### 4. Corners: square, legend box or fillet

For each corner of the snapped rectangle, the network's outside region inside the rectangle that touches that corner
(if any) is the corner piece. With no piece the corner is square. With a piece, two shapes are fitted to its boundary
and compared by measured likelihood:

- **legend box**: a rectangle in the corner whose two inner edges are printed rules, snapped as in section 3 (label
  rule 3: the edge runs just outside the box on the map side, so between close rules the one nearer the map);
- **fillet**: a circle arc, its radius fitted to the printed arc ink nearest the map (label rule 2: the inner edge of
  the innermost arc).

Each shape's likelihood uses the measured spread of the border about labelled box edges and arcs and the measured
priors and sizes (section 6). No `ARC_MAX`, `NOTCH_*`, `lam_notch` or `beta`. Mid-side notches are gone: every
labelled notch is a corner box.

### 5. Removed blocks stay a separate step

Compass roses, SECTION badges and legend blocks floating in the map are a different detection problem (owner,
2026-12-03). They stay as today's step (`blocks.py`), run inside the new cut, unchanged, with its typed price and
bounds; that step keeps reading today's learned chances (long-line curve included) until it gets its own work. Pages
listed with several maps keep today's per-pixel path.

### 6. What is measured from the training frames (stored in the frame `model.json`)

All on the training pages only, from held-out chances:

- the offset of the network's border from each labelled side (quick try: robust sd 9.5 px, median +1.9 px, on 174
  sides of 51 pages);
- the share of sides that are the page edge (quick try: 30 of 204);
- the same offset about labelled corner-box edges and arcs; how often a corner is square, box or fillet; box sizes;
  fillet radii (72 arcs).

Families are Gaussian on a stated scale, or a mixture whose count is chosen by held-out likelihood; nothing is typed.

### 7. What is written per page

Today's files (`outside.png`, `outline.json`, `erased.png`, `outside_prob.npz`), and in `pages.json` each side's and
each corner's certainty (section 3), so the least certain pages can be listed for the eye. No threshold is applied.

### 8. What leaves the code

The staged search and all of `shape.py`'s search (`frame_search`, `_refit`, starts, windows), `notches.py`, the
two-start objective, `run.PARAMS`'s `lam_notch` and `beta`, `paper.on_paper`'s slide, and the constants `ANGLE_MAX`
(except as `rules.py` reads it), `BOW_MAX`, `TILT_MAX`, `ARC_MAX`, `REACH`, `NOTCH_*`, `REFIT_*`. `rules.py` is
unchanged. The long-line curve stays only for the block step (section 5).

## Why not the exact joint search (tried 2026-12-02/03)

The first plan scored every combination of printed lines as sides, notches and boxes. Measured on the training
pages: up to 2,874 horizontal and 3,401 vertical pieces per page, 55-660 s per page against today's 17-23 s, and up to
6x10^10 notch combinations, mostly city blocks. Joining pieces into longer lines did not help: a free quadratic fits almost any two pieces that
do not overlap along their length, so no pair of pieces earned a posterior above 1/2. A quick try of the
network-first method on six pages ran in 4-6 s each and cut 1964 sheet 4 and the five newly labelled pages right by
eye, with one corner-box edge on an inner rule (1980 sheet 1).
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

1. A frame-like line inside the map well away from the network's border (the 1964 case): not a side.
2. A double frame rule: the side is on the inner rule's inner edge.
3. A side with no printed rule (test 1929 p14 left): the page edge.
4. A frameless page: four page edges.
5. A corner legend box with a double rule on its map side: the box edge on the rule nearer the map (the 1980 case).
6. A filleted corner: an arc on the innermost printed arc; a square corner with a little stray outside reading: square.
7. A wobbly border over blank paper on one side: the side still on its printed rule.

Real pages: 1964 sheet 4 and the six quick-try pages; the four long map lines of goal 2. For the owner's eye before
anything is built on it: per series, contact sheets of every page, today's cut beside the new one, thick bright
outlines, under 8,000 px a side, captioned "RESULT, not a training image", and the pages listed by their least
certain side or corner. Scores on the training (held out) and test pages are reported beside today's, never used to
choose.

## What runs

1. The method is built in the package (`pipeline/src/sfzmaps/frame/`) with its tests.
2. Read-only over every page of every series, from cached chances (the current model), the contact sheets are drawn for the owner. Nothing in the pipeline changes until he has looked.
3. Then, on this branch only: `frame-model` (heads refitted with the three new training labels, the measured spreads
   stored; GPU, one process at a time) and `frame` for the series `main` places, with `SFZMAPS_MAX_USD=0`. No
   `edition-*` or `period-*` stage. Nothing after `frame` is rebuilt until the owner says so. No push or pull request
   without his word.

## Known remainder

- Removed blocks keep today's typed price and bounds and the long-line curve (section 5): their own work is next.
- `rules.py`'s trial settings (issue 72).
- A frame side drawn with no straight rule found gets the page edge.
