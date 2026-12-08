# One frame per year: design

> 2026-12-07 (owner: "Yes drop the rule line cut. Go with the running sum."): the frame no longer looks for printed
> rules and no longer picks sides. Each page's frame is the rectangle with the largest sum of the network's log odds
> of "inside the frame" (map or removed block against outside), found exactly on the network's own grid at every
> tilt and then refined to page px (`frame/sumrect.py`). The page's edge adds nothing, so a side the scan cuts off
> runs to the page edge, and a page with no side on it keeps its whole page. The rectangle was checked against the
> traced frames of the labelled pages, and the owner judged whole-page sheets of every series' cuts by eye ("Good to
> ship"); snapping sides to rules had caused the big misses, most of the code and most of the fitting time. Gone with it: rule finding and rule-shared chances, side
> candidates and side picking, the year's frame shape (each sheet's rectangle is its own), and the model numbers
> that fed them. Kept: the corners (one style and radius per year; a legend box's edges now come from the network's
> map/not-map output, never from rules), the removed blocks, and the learned chances (one curve for all ink).
> Later the same day (owner: "Why do you keep overriding the network output when it's basically the only thing that
> is reliable?"): the corners follow the network too. Each corner, on its own, is square, rounded or a box, whichever
> keeps the most of the same log odds (searched exactly to the pixel, a cut at least one network patch deep, since a
> thinner one lies between the network's cells). Gone: printed-arc strokes, border-point families, the corner model
> and the year's shared corner style (no sharing across a year in this build; the owner judges the sheets).
> The sections below describe the earlier design.

> 2026-12-05: the exception branch (P(shares), the exception share e) is dropped. Every sheet of a year has the same
> printed frame; a sheet measuring a few tens of px off is the scan distorting, which placement and the warp fix.
>
> 2026-12-05, later (owner approved): the 12-03 side failures came from the side picking, not from a lack of a year
> frame. A rule's evidence was log(coverage) and a short scrap's own slant ran across the whole side. Now:
> - a rule candidate scores the log odds of its coverage under a side's frame rule against any other line in the
>   span, measured on the labels (the page edge scores 0; the likelihood is in the last point);
> - a ruled side's slope and bow are a Gaussian posterior: prior from the labelled sides about the network's
>   rectangle, the piece's own fit with a spread measured for pieces of its length;
> - the year's size, corner type, corner size and style stay soft priors with measured spreads (owner: sheets are
>   "PROBABLY very similar", never a hard rule either way); each sheet's recorded way_up (inputs/page_kinds.csv) turns
>   the year's frame for scans lying on their side. Whole years scanned on their side (1929, 1935, 1964-1980:
>   way_up 90) are turned alike, so their sheets share axes; only 1921 Section 12 (90 among 0s) is turned against its
>   year. 1980 p34 (-90 among 90s) is a half turn from its year: the same axes.
> - a rule's coverage is a covered count k of the span's n columns under a beta-binomial whose share is drawn from
>   a mixture of Beta distributions, one for frame rules and one for other lines (so a share means the same at any
>   span length); the candidate scores log P1(k | n) - log P0(k | n).
>
> 2026-12-06, round 3 (owner approved; the side-model review): every side-picking term is measured as it is used,
> in the network's fitted rectangle, its spans and its rules' faces (`measure.side_rows`), on lines short of the
> opposite network side:
> - the year's size is log(sheet's frame size / the year's) with centred components, widths and heights each on
>   their own; whether each sheet's axis draws its own component or a year's axis one is chosen by held-out
>   likelihood (each sheet's own: 231.98 against 230.48);
> - the charge prod(1 - cov r) is gone. Every line's reading adds log g_out / g_in to each candidate inward of or on
>   it, g measured on lines outside against inside the labelled frame, given which side of the network's edge the
>   line lies (each family beside a uniform over every logit), times a measured power tau (0.28): neighbouring
>   lines read alike, and untempered the readings cost 57 nats of held-out log chance;
> - a rule candidate carries a flat prior 1 / X on its position and 1 / (other lines per px) for which line it is;
>   the page edge sits at the paper's edge with its own offset family;
> - a frame rule's coverage is a beta-binomial weighted by each line's match to the label; another line's is a share
>   near the network's edge and a log-normal length cut by the span far from it (each form chosen by held-out
>   likelihood).
>
> 2026-12-06, round 4 (owner approved): nothing shared across a year is in px, since one year's scans differ in
> resolution (1921 Section 12 is scanned at about twice the others' px and was forced to a frame half its size).
> Sections 2 and 3 are replaced by:
> - the year shares its frame's shape a = log(W / H) (a turned sheet's upright frame), not its size; each sheet's
>   scale is its own, with no prior from other scans. `sheet_aspect`: a sheet's log aspect about its year's, centred
>   components, each sheet its own (held-out 86.30 against 81.18 for one per year; 36 aspects of 10 series);
>   `year_aspect`: the Student-t predictive of the 19 series' mean log aspects (df 18, -0.157, scale 0.081);
> - a combo of a sheet's width pair i and height pair j (e = log(d_i / d_j)) adds, given a and the sheet's component
>   k: both axes ruled, log N(e - a; s_k) + (log(X / d_i) + log(Y / d_j)) / 2 (the aspect's density in place of
>   one rule's flat position prior per axis, halved between them); a cut width log Phi((a - e) / s_k), a cut height
>   log Phi((e - a) / s_k) (the other axis and the year's shape predict the cut one); both cut 0;
> - gone: the px year size, the free size on the page side and the px overhang. No scale-free overhang can be
>   measured: no training label has one axis cut and the other ruled in a series with a measured aspect;
> - the corner radius is a share of the frame's long side, not the page's (a page's size depends on its crop):
>   predictive scale 0.072 against 0.191;
> - duplicate scans (`inputs/<series>/duplicate_scans.csv`) are not map pages to the frame stage.

Date: 2026-12-03. Extends `2026-12-03-frame-from-network-border-design.md` (the per-page method, built on this
branch through commit 5bc6b17), whose standing rules, goals and anti-goals still bind. Status: the owner asked for
this ("The frames aren't independent for the year. Each sheet of the year has roughly the same frame", then "Make a
brainstorm plan first, then proceed with sdd"); the approach and the calls marked "my call" below are Claude's.

## Why

Task 8 ran the per-page method on all 369 map pages. The owner called 18 bad. A replay of every step on those pages
(bit-equal to Task 8; traces and numbers kept in the session notes, not in git) found:

1. **A side goes where the network's edge is; a line's length barely counts** (12 pages). `snap.snap_edge` scores
   each candidate by its distance from the fitted border under `fit_side` (about 10 px, measured on the training
   pages, where the network's edge was good) plus log(coverage). Where the network's edge is 100-300 px off
   (margins, the blank band above a frame, text, legends) a full-length frame rule scores as impossible: the page
   edge wins (1990-1996-height p05 top: the page edge beats a rule covering 99% of the side, 250 px in, by 16 log
   odds), or a short scrap at the network's edge wins (1935 p05 top: a rule covering 7% beats the full frame rule
   142 px away). The scrap's tilt and bend (`snap.fit_rule_edge`) then run across the whole side: the slanted tops
   of 1929 p09 and 1935 p05, and the curved bottoms of the coastal-zone sheets (bow -261 px from a 225-column line).
2. **Corners**: the network's own rounded border made fillets win over square printed corners (10SU,
   2000-digital-zoning p01); the 1921 title-box edges use a spread fitted on 3 boxes.
3. **Removed blocks** (today's step, unchanged): ellipses punched into coastal-zone hatching and 1990-1996-zoning p31.
4. **Coastal-zone sheets have no frame** around the map; the method offers only rules and the page edge.

The owner then: "The frames aren't independent for the year. Each sheet of the year has roughly the same frame."
Task 8's own cuts agree: the frame's width and height vary by a few px between the sheets of a year (median absolute
deviation 1-30 px in every series from 1960 on; 4-17 px in height before), while the bad pages are 95-1,600 px off
their year's size. Corner style is shared too: every other sheet of 10SU's and of 2000-digital-zoning p01's years
has square corners.

## Goals

1. Each year's sheets share one frame size (width and height between the frame's sides) and one corner style and
   fillet radius, worked out from all the year's sheets together. Each sheet places that frame itself (position,
   tilt) and each side still sits on a printed rule or the page edge.
2. A sheet that does not share its year's frame (a text page, an inset sheet, a coastal-zone sheet) is allowed, by a
   measured share, and keeps its own per-page cut.
3. The 9 side failures, the index-map page and the two false-fillet pages come out right (judged by eye, whole
   pages); the pages that were right stay right.
4. Every new number is measured on the training frames; the test frames choose nothing.

## Non-goals

- The network, `rules.py`, the per-page steps 1-2 (border, rectangle), the removed-blocks step: unchanged.
- The 1921 title box (cause 2, second half) and the holes punched by the blocks step (cause 3): parked, next.
- What the coastal-zone and inset sheets should be cut to: the owner's open question (they fall out as exceptions
  and keep today's per-page cut here).
- Rebuilding stages after `frame`.

## Anti-goals

- A second pass that refits from the year's first cuts (the loop infers, it never learns from its own solve).
- A per-series code path or typed per-series number. The year's frame is an inferred quantity of each series'
  pages, the same code for every series; its spreads are measured on the training labels.
- A typed threshold, window or "widened by" factor; a side on blank paper.

## Approaches

- **A. Joint inference over each sheet's candidates (chosen).** Each sheet's side step already scores every
  candidate (each printed rule and the page edge) per side. Keep those scores. For each axis, the year's frame size
  is a hidden number; each sheet either shares it (its pair of opposite sides is that far apart, within the measured
  sheet-to-sheet spread) or is an exception. The year's size comes out of all sheets' candidate pairs together; each
  sheet then picks its pair given it. Cheap (no network rerun, a 1-D posterior per axis), exact on a grid, and it
  uses the per-page method's evidence unchanged.
- **B. Consensus second pass.** Cut every sheet alone, take the year's median size, recut the outliers with it as
  a prior. Simpler, but it learns from its own cuts (anti-goal) and lets the first cuts' errors set the prior.
- **C. A year template registered to each sheet.** Build the year's frame from its recurring long rules and register
  every sheet's rules to it. Heavier: a second placement problem, and nothing it adds over A for straight frames.

## The design

### 1. Per sheet, as now, but keep the evidence

Steps 1-3 of `shape.decide` run per page as today. `snap_edge` also returns every candidate of the side (kind,
inner position, coverage, score in logs), not only the best; `decide_corners` also returns the page's corner
evidence by style and radius (the per-corner log-likelihoods `_page_decision` sums). Positions are in the sheet's own
rectangle coordinates (its tilt), so the spacing of a left candidate i and a right candidate j is a frame width
along the sheet's own axes.

### 1b. The network's edge may be off (my call, needed for 2 to work)

Today's side score charges the candidate's distance from the network's fitted side under `fit_side` alone, so a
full-length rule 250 px from a spilled network edge scores 19-25 nats below the page edge (trace report). No year
term could outweigh that: the year step would call those sheets exceptions and keep the wrong cut. So `fit_side`
becomes a two-part mixture: the measured Student-t (the network's edge is right) or "the network's edge says nothing
here", uniform over the page's side length (the network's edge is off). The mixture weight is fitted by EM on the
same training side offsets, with a Jeffreys (Dirichlet 1/2) prior, so it is measured and never zero. With the edge
off, the candidates are weighed by what is left: coverage, the lines inward of them, and, in step 2, the year's
size. This is the "network right or badly off" change proposed to the owner before the year-level idea, folded in.

### 2. The year's frame size (per series)

For a series' sheets s, per axis (width: left/right; height: top/bottom) the pair options (i, j) with spacing d_ij
and pair score q_ij = score_i + score_j (each side's `snap_edge` score with 1b's mixture). With
A_s(W) = sum_ij exp(q_ij) f(d_ij - W) for the width pairs, B_s(H) likewise for height, and A'_s, B'_s the same sums
with g_s in place of f, a sheet shares the year's frame on both axes or on neither (one indicator per sheet, my call:
a text, inset or coastal sheet differs on both):

    L(W, H) = prod_s [ (1 - e) A_s(W) B_s(H)  +  e A'_s B'_s ]

- f: the sheet-to-sheet spread of a year's frame size (px), the Student-t predictive of the labelled frames' sizes
  about their series' mean, from series with two or more labelled training sheets (measured, `spreads` machinery).
  A labelled axis with a page-edge side is left out of f (my call: censored labels would need their own fit, and
  1921-1948 still has 2-7 labelled sheets per series with ruled sides). A series whose sheets have no ruled pair on
  an axis gets only a lower bound there from the censored pairs; that is accepted and shown in the pictures.
- A page-edge side means the printed frame runs to or past the page: the spacing is then a lower bound, and the pair
  uses the survival 1 - F(d_ij - W) instead of f (a censored observation; 1921-1935 scans cropped inside the frame).
- g_s: how frame sizes look when a sheet does not share its year's frame: the predictive of all labelled frames'
  sizes as shares of their page's side, on sheet s's page (measured).
- e: the share of sheets that do not share their year's frame: the Jeffreys posterior predictive of the labelled
  count, (count + 1/2) / (sheets + 1) (my call: the labels hold no such sheet; the inset, coastal and text sheets
  are found by the mixture, not listed).
- (W, H) on a 2-D grid fine enough that halving its step changes no sheet's choice (computational); the posterior
  is kept, not only its mode. (W, H) have a proper prior, g on the series' median page side per axis (my call after
  the Task 3 review: a flat prior over the grid made P(shares) and the mode depend on the grid's range). An axis on
  which every pair of the year is a page-edge pair is reported as a lower bound, not a mode.
- In P(shares), a page-edge pair is a lower bound in both branches (f's and g's survival), so the two branches'
  evidence is in one unit; choosing a sheet's own cut uses g's density (below).
- Each year-axis follows ONE of `year_size`'s components, not each sheet independently (my call, after Task 3 and
  the measured leads, 2026-12-03: the labels show tight years, e.g. every height within 30 px, and loose ones, the
  1929/1935 widths in two groups near 4,750 and 5,270 px; a per-sheet mixture let a sheet 150-300 px off a tight
  year cost only 3-4 nats). So L(W, H) = sum over (k_w, k_h) of pi_kw pi_kh prod_s [ ... f_kw ... f_kh ... ], pi
  the components' measured weights; the posterior keeps (W, H, k_w, k_h).
- A sheet's own pair (the exception branch, and every per-page decision with no year) is the best pair of opposite
  sides with positive spacing under q + log g, never each side's argmax alone (measured 2026-12-03: with the
  network-off component a side alone can take a rule on the far side of the page, 4,000-6,300 px from its fitted
  side; the pair rule removes it). Choosing that pair weighs every pair, page-edge pairs
  included, by g's density at its spacing, since the cut a page-edge pair makes has that spacing (my call: a
  probability beside a density per px favoured page edges by 5-8 nats for units, not evidence). The evidence for
  P(shares) treats a page-edge pair as a lower bound in both branches (above).

### 3. Each sheet's sides given the year

First the sheet's marginal P(shares | data) against P(exception | data), integrating over the year's (W, H) (my
call: comparing one sharing pair with the whole exception mass would lean every sheet toward exception). If it
shares, it takes its most probable width pair and height pair given the year; if not, today's per-page choice with
1b's mixture. Certainties and log odds come from that posterior. A chosen rule is followed as today
(`fit_rule_edge`), then `snap_frame`'s neighbour loop.

### 4. The year's corner style and radius

The corner evidence is computed on each sheet's frame after step 3 (its sides given the year), not before. The
page-level corner decision (`corners._page_decision`) then sums its per-corner evidence over the year's sheets whose
step-3 decision is "shares" (my call: a sheet's evidence counts whole or not at all; a weighted power of a
likelihood is not a probability): one style and one radius per year, the radius as a share of each frame's long side L
(as `model.radius` is; round 4: it was the page's), so pages of one series that differ in size share it. Legend boxes stay per corner and per sheet.
An exception sheet decides its corners alone, as now.

### 5. Where it runs

Stage `frame` already runs per series (`run.predict_series`). It becomes: (a) per page in the pool, steps 1-3 with
every side's candidates, returning a compact record; (b) in the parent, the year's (W, H) and each sheet's P(shares)
and pairs; (c) per page in the pool, the sides given the year and the corner evidence on that frame, returning a
compact record; (d) in the parent, the year's corner style and radius; (e) per page in the pool, the corners, blocks
and outputs. Steps 1-2 may be recomputed in each pass (deterministic) or carried in the records: the builder's
choice. Pages with several maps and pages with no map region stay out of the year (they are decided as now).
`outline.json` records the year's size (mode and spread), the sheet's P(shares) and the year's corner style and
radius. Dev and test scoring infer the year from every page of the series except the sheets of the scored sheet's
own fold (my call: the held-out sheet is scored as a new page would be).

### 6. What is measured (stored in `model.json["border"]`)

`fit_side`'s mixture weight (1b), `year_size` (f), `free_size` (g, as a share of the page side), `exception_share`
(e), with `fitted_on`. All from the training labels; a series with one labelled sheet adds nothing to f. The first
plan task measures them and prints them before anything else is built.

## How it is checked

- Unit tests per part: candidate lists equal today's best choice; the mixture puts a full rule 250 px from the
  network's edge within reach of the page edge; the year posterior on synthetic sheets (all share; one exception;
  one page-edge side censored; one sheet whose network edge spilled 300 px, which must take the year's pair); corner
  pooling; dev scoring excludes the fold.
- Every map page decided again, read-only, with the year step: whole-page contact sheets of every series, and the
  bad pages' sheet again, for the owner's eye. No scores against the tracings.
- Seconds per page reported beside Task 8's (median 12.5 s).

## Known remainder

Parked for after this: the 1921 title box; the blocks step's holes; the short-scrap bend (if any side still copies
a scrap's bow after this); the coastal-zone and inset sheets (owner's question); issue #82 (a trained edge model).

## As built

The design above says "Student-t" for f, the sheet-to-sheet spread of a year's frame size. As built, `year_size` is a
Gaussian mixture (`Family`) fitted to the measured sizes. The overhang is not a Student-t either: it is a fixed table
on log o, taken from the posterior of the noisy observation under the Jeffreys prior, and the year model reads only
that table.
