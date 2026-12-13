# The frame from the network's border: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every page's frame cut comes from the network's own border turned into straight printed lines (one
rectangle, each side a printed rule or the page edge, each corner square, a legend box or a fillet), every number in
it measured on the training frames, replacing the staged outline search that cut 1964 sheet 4 at 50%.

**Architecture:** `border.py` takes the network's calibrated chances (no long-line curve), keeps the largest map
region and fits one rectangle to its boundary by EM (each point on a side or elsewhere). `snap.py` moves each side
onto the printed rule (or the page edge) with the highest measured posterior and fits the side to that rule's inner
edge. `corners.py` decides each corner (square, box, fillet) by measured likelihood. `spreads.py` holds the measured
families; `measure.py` fits them on the training pages' held-out chances. `shape.decide` chains these, then runs
today's removed-blocks step inside the cut; `run.py` stores the measurements in the frame `model.json`.

**Tech Stack:** Python 3, numpy, scipy, opencv, torch (heads only, unchanged), pytest; the `sfzmaps.frame` package.

**Spec:** `docs/superpowers/specs/2026-12-03-frame-from-network-border-design.md` (binding; read it fully before any
task). Starting point: the owner-approved quick try (a border from the network, a fitted rectangle, the printed rule
lines, the snap, the corner box); it is not code to copy (its "3 sd" strip, the `band`/`kept_box` conditions, the 1/4
grid and the midpoint offsets go, see "Decisions" below). Background measurements: remake them with
`pipeline/scripts/frame_border_measure.py` and `pipeline/scripts/frame_rule_readings.py`.

## Global Constraints

Every task's requirements include these (spec "Owner decisions", "Anti-goals", repo `AGENTS.md`):

- No threshold, penalty, window, bound, limit or "widened by" factor typed by hand in the frame decision; anything
  numeric is learned or measured from the training frames. Computational settings (a convergence tolerance at float
  resolution, a bin per px) only where they cannot change the answer, named as such in a comment.
- One method for every map: no code path or number that depends on series or year.
- Probabilities with measured spreads: each family Gaussian on a stated scale, or a Gaussian mixture whose count is
  chosen by held-out likelihood, never typed.
- The test frames (`pipeline/inputs/frame-labels-test/`) never fit or choose anything; they are scored and reported.
- A side is a printed line or the page edge; blank paper never moves a side or a corner-box edge.
- No search over angles and no nudging a rectangle to lower a cost: the tilt comes out of the fit.
- Deterministic (same bytes on rerun, in 1 or 4 worker processes) and fast per page; `$0`.
- Pictures for the owner's eye before anything is built on a result (Task 8 stops for his look).
- `rules.py` byte-identical. It reads `shape.ANGLE_MAX`; that constant stays in `shape.py` with the comment "read only
  by `rules._angles` (issue 72)" and nothing else reads it. `blocks.py` unchanged. `layout.py` unchanged.
- Work only on this branch. No push, no pull request, no merge, no `git stash`. Never commit `pipeline/data/`.
  Never run an `edition-*` or `period-*` stage. No `sfzmaps` command and nothing written under `pipeline/data` before
  Task 9, except `uv run sfzmaps build --write-dvc-yaml` in Task 7 (writes only `pipeline/dvc.yaml`).
- Tests targeted only: `cd pipeline && uv run pytest tests/<file> -q`. No trivial assertions, no tests of numpy,
  scipy, opencv or torch, no whole-suite run per task.
- Commit messages end with:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_01UjTgrjaAFkrJzzkBAuCpH3`.
- Module docstrings in the package's style: what the module decides, from what, and the owner rule behind it.

## Measured values the tests draw from

Synthetic tests use only these (cite the row in a comment). Lengths in px are scan px, unscaled (print features at
the scans' resolution); sizes are shares of the page's long side.

| figure | value | source |
|---|---|---|
| fitted side about the labelled side (174 rule sides, 51 training pages, held-out chances) | median +1.9 px (inward), robust sd 9.5 px; p5 -20.4, p95 +22.5, p1 -74.0, p99 +75.1 | the quick try's measurement, remade by `pipeline/scripts/frame_border_measure.py` |
| sides that are the page edge | 30 of 204 | quick try |
| frame rule then bar (synthetic page) | 5 px rule just outside the map, 15 px bar 10 px further out | `tests/synthetic_frame.py` |
| side with no printed rule | labelled edge 12 px in from the scan edge, no rule piece | the label files (test 1929 p14 left) |
| the 1964 sheet 4 line | raw reading 0.225, 0.414 of the frame span, 0.090 of the page from the edge, thickness 10.6 px, frame rule ~0.045 of the page from the edge | the label files and a quick try on that page (top side at -2334 of half-height 2632) |
| corners on 51 training pages | 72 fillets, 3 boxes (1960/1, 1975 p02, 1980-1990-zoning p01), 129 square | `pipeline/scripts/frame_border_measure.py` |
| box depths, share of long side | 0.109, 0.117, 0.117, 0.109, 0.195, 0.243: log mean -1.962, log sd 0.347 | `pipeline/scripts/frame_border_measure.py`, sizes over page sizes 6600, 6600, 5100 px |
| fillet radius | p5 115, p50 236, p95 256 px (72 arcs); share 236 / 5400 = 0.0437, log sd ln(256/115)/3.29 = 0.243 | `pipeline/scripts/frame_border_measure.py`; 1929/1935 pages 5,400 px long |
| network reading (p1 + p2) of the printed rules just outside the labelled sides (177 sides with a rule outward, of 204 on 48 of the 51 training pages; held-out chances, `run.chances`, no curve; placement-one-process model of 2026-12-03) | innermost rule: median 0.680, robust sd 0.253, p5 0.154, p25 0.448, p75 0.818, p95 0.933, 27% at or below even odds; rules further out (137 sides): median 0.859, robust sd 0.180; innermost rule a median 2 px (max 8) outside the labelled edge | `pipeline/scripts/frame_rule_readings.py` (middle half of each side, every column walked outward from the label edge, runs of `rules.rule_labels` px, ink-weighted) |
| label vertex scatter and grid | a hand's vertex sits a robust sd 1.1 px from its line; coordinates on whole px (1929 p05/p08, 1935 p04/p08, 1948-1975, 1980-1990-zoning p01, 1990-1996-zoning p24, 1996-2000, 2000-digital) or tenths (the rest) | `pipeline/scripts/frame_border_measure.py`; the label files |
| label reading of the 54 training labels (`measure.label_frame`: page-edge sides read against the paper's edge, side curves by their own EM, spread the label's side stray) | 72 fillets (radius median 239 px, p5 120, p95 257), 6 boxes, all real (1960/1, 1964 p02, 1968 p02, 1972 p01, 1975 p02, 1980-1990-zoning p01 inset; depths 1228-1374 px), 138 square, no strips; 29 of 216 sides the page edge | `pipeline/scripts/frame_border_measure.py` (placement-one-process dev logits and scans, 2026-12-03, fix round 1) |
| runs of a framed side the border does not hold | 16 runs on 175 framed sides of 51 pages: median 74.5 px (1.36 network patches), p25 34, p75 203, p95 408 px (9.4 patches), max 496 px (10.8 patches) | `pipeline/scripts/frame_border_measure.py` (placement-one-process dev logits and scans, 2026-12-03, fix round 1) |
| fitted arc about the labelled arc (`corners._fit_radius`, the fillet likelihood over all four sides, less the labelled arc's face, both about the fitted rectangle; 72 fillets; a fold whose fit collapses scored with its best smaller fit) | 0.925 at +3.2 px sd 37.2, 0.075 at +262.9 sd 198.0 | `pipeline/scripts/frame_border_measure.py` (placement-one-process dev logits and scans, 2026-12-03, fix round 2) |
| border points about the labelled framed sides (651,826 points of 175 framed sides, uniform elsewhere share 0.0097) | 4 Gaussians, median +0.76 taken off: 0.587 at +3.6 px sd 8.5; 0.217 at -11.3 sd 6.7; 0.137 at -7.9 sd 31.3; 0.059 at +99.3 sd 141 | `pipeline/scripts/frame_border_measure.py` (placement-one-process dev logits and scans, 2026-12-03, fix round 1) |
| fitted side about the labelled side (175 framed sides, rectangle EM with the measured point family) | 0.920 at +0.30 px sd 9.0, 0.056 at -27.1 sd 19.2, 0.025 at +103.7 sd 48.6 | `pipeline/scripts/frame_border_measure.py` (placement-one-process dev logits and scans, 2026-12-03, fix round 1) |
| border points about a labelled arc (16,504 points; a point the arc's when nearer than all four sides) | 0.787 at -1.4 px sd 13.2, 0.213 at +18.3 sd 45.4 (median +0.20 taken off) | `pipeline/scripts/frame_border_measure.py` (placement-one-process dev logits and scans, 2026-12-03, fix round 2) |
| boxes on the 51 pages (3 real labelled boxes with dev logits, no strips) | the held-out network leaves most of the real boxes uncut: point_box 0.461 at -584 sd 264, 0.539 at +106 sd 76 (all four sides); fit_box one Gaussian -472 sd 547 (6 box edges); box depths (log shares, across top/bottom, across left/right) jointly, posterior predictive: Student-t 1 df about (-1.523, -1.556), scale matrix [[0.0957, 0.0501], [0.0501, 0.0455]] (shares 0.186/0.208, 0.207/0.187, 0.269/0.242) | `pipeline/scripts/frame_border_measure.py` (placement-one-process dev logits and scans, 2026-12-03, fix round 2) |
| page corner style and radius on the 51 pages (72 fillets) | 18 rounded pages (four fillets each), 33 square; a rounded page's radius (mean log share of the long side), posterior predictive: Student-t 17 df about -3.185, scale 0.191; a fillet about its page's: pooled within-page sd 0.0448 (54 df). Round 4 (2026-12-06, 54 training labels): as a share of the labelled frame's long side, Student-t 17 df about -3.016, scale 0.072; within-page sd 0.0448; arc coverage on it: fillets 38 whole, the rest 0.533 at -2.15 sd 1.17, 0.467 at -0.035 sd 0.019; 103 square corners, 2 without a stroke, the rest 0.460 at -5.49 sd 0.74, 0.540 at -3.16 sd 1.07 (`tests/synthetic_frame.py` `PAGE_RADII`, `COVER_*`) | `pipeline/scripts/frame_border_measure.py` (placement-one-process dev logits and scans, 2026-12-03, fix round 2) |
| printed-arc coverage at a corner between framed sides (`corners.arc_cover`: the angular coverage of the arc stroke a fillet would take on the page radius's predictive alone; labels' sides; 72 fillets, 94 square corners) | fillets: none without a stroke, 50 the whole quarter arc, the other 22 log coverage 0.471 at -1.81 sd 1.31, 0.529 at -0.04 sd 0.03; square corners: 2 without a stroke, none whole, the other 92 log coverage -4.11 sd 1.51 (median 0.017, max 0.32); outcome shares by the Jeffreys predictive | `pipeline/scripts/frame_border_measure.py` (placement-one-process scans, 2026-12-03, fix round 2) |
| side picking (`measure.side_rows`, `_side_fields`, `_reading_power`; 216 labelled sides of the 54 training pages, 187 ruled and 29 on the page edge, 11187 other lines short of the opposite side, all in the network's fitted rectangle and spans) | the network's side less the frame rule's face 1.89 px sd 9.24, uniform share 0.033; less the paper's edge 0.838 at -2.27 sd 0.16, 0.162 at -0.96 sd 0.34, uniform share 0.150; frame-rule coverage beta-binomial 0.672 Beta(1.045, 0.099), 0.328 Beta(567.3, 1.562); another line's near the network's side a share (held out -903.5 against -994.2 as a length): 0.182 Beta(1.49, 1015.6), 0.518 Beta(0.521, 3.07), 0.300 Beta(86.6, 0.673); far from it a log-normal length cut by the span (-74353.6 against -75583.7 as a share): 0.9865 at log px -21.35 sd 7.19, 0.0097 at 6.20 sd 0.85, 0.0038 at 5.38 sd 0.10; other lines 0.0123 per px inward of the labelled side; a line's reading (logit) outside / inside the frame, inward of the network's side N(0.04, 0.79) beside a uniform over every float64 logit of share 0.035 / 3 Gaussians (0.381 at -12.4 sd 1.77, 0.558 at -8.39 sd 2.65, 0.061 at -1.07 sd 5.22), share 5e-5; not inward of it 3 Gaussians (0.437 at 1.71 sd 0.78, 0.444 at 9.59 sd 3.32, 0.118 at 14.6 sd 1.45), share 0.0015 / N(1.08, 1.01), share 0.30; the readings' summed log ratio times 0.281 (per fold 0.21-0.45). Each side picked by its fold's model fitted on the other folds: 164 of 187 ruled and 28 of 29 page-edge sides right, log chance -111.6; untempered 165, 27, -169.0; without readings 155, 28, -128.3; without the line rate 156, 28, -148.3; without coverage 155, 28, -112.1; the year's size log(sheet / year) 6 centred components sd 0.00029, 0.00095, 0.0021, 0.0021, 0.0085, 0.081 (weights 0.121, 0.197, 0.186, 0.132, 0.252, 0.112), each sheet its own (held out 231.98 against 230.48 one per year axis). Round 4 replaces the size by the shape: a sheet's log aspect log(W / H) about its year's, 3 centred components sd 0.00094, 0.0097, 0.089 (weights 0.478, 0.305, 0.217), each sheet its own (held out 86.30 against 81.18 one per year; 36 aspects of the 10 series with two or more fully ruled sheets); a year's log aspect, Student-t 18 df about -0.157, scale 0.081 (19 series' means) | `tests/synthetic_frame.py` `FIT_SIDE` .. `READING_POWER`, `SHEET_ASPECT`, `YEAR_ASPECT` (placement-one-process scans and labels, 2026-12-06) |

The tests use the side row (+1.9, 9.5) for the fitted side and box edge, the measured fitted-arc row for the fitted
arc, and the side row's sd about mean 0 for the point families (the +1.9 is the fitted side's, Task 3); the measured
point and box families (rows above, Task 5) are not drawn into synthetic pages. `tests/synthetic_frame.py::measured_model()` (Task 2) builds that `BorderModel` once.

## Decisions this plan makes where the spec is silent (coordinator: confirm or change)

1. **Two levels of spread.** The EM (spec 2) needs the spread of single border points about a side; the snap (spec
   3) needs the spread of the fitted side about the labelled side (the quick try's 9.5 px). Both are measured
   (`point_*` and `fit_*` families, Task 5), the first with a uniform "elsewhere" component in the fit.
2. **"Nearly tied, the one nearer the map wins" (spec 3, 4)** is made a likelihood, not a cut-off: a candidate's
   score is multiplied by the chance that the rules it would keep between itself and the map are map,
   `prod_j (1 - cov_j r_j)` over the same-family rules inward of it that overlap its span (`r_j` the rule's reading,
   the ink-weighted mean of the network's p1 + p2 along it; `cov_j` its coverage of the span). That is label rule 1
   ("the edge lies between the innermost rule and the first map ink") as a probability; map rules read ~0, so far rules
   cancel. Simpler option beside it: the spec's score alone (the quick try), which put the 1980 sheet 1 box edge on
   the wrong rule.
3. **Full resolution** everywhere (the quick try's 1/4 grid could move a near tie by 2 px) and **offsets as the
   median over the side's span** of per-column differences (not at the midpoint), the same statistic in measurement
   and decision.
4. **Corner hypotheses are scored on the piece's border points with each point weighted 1 / patch px** (patch px =
   page long side / `layout.LONG_PATCHES`): one network patch is one independent reading; without it every corner
   posterior is 0 or 1. Pages are ranked for the eye by the least `log_odds` (winner vs runner-up) of any side or
   corner.
5. **The corner piece is used as the spec says** (the outside region inside the rectangle touching the corner). The
   side strips usually make it a ring touching all four corners; "square" is then a hypothesis like the others and
   wins unless a box or fillet explains the points better (no "3 sd" band).
6. **Fillets only between two framed sides** (every labelled arc is); boxes at any corner, page-edge corners too.
7. **Box depths and fillet radii as log shares of the page's long side** (scans differ in resolution).
8. **Labelled corner kinds** (Task 5) by BIC on the label's vertices (square 0, fillet 1, box 2 parameters), with
   the label's own edge spread fitted by the label's rectangle EM. Checked against the 72 arcs and 3 boxes of the training labels.
9. **The removed-blocks step runs on today's learned chances inside the cut** (spec 5), without `paper.on_paper`'s
   slide (spec 8 removes `paper.py` whole). `outside_prob.npz` keeps today's content (the learned chances); nothing
   outside `frame/` reads it. The per-pixel path for pages of several maps (none listed today) runs on the network's
   chances with `rules.share`, so the long-line curve feeds only the blocks step (spec 8).
10. **`side_ink_left` and its page ranking go**; `pages.json` ranks by the least certain side or corner (spec 7).
11. **Dev scores use a border model fitted without the scored page's fold** (its measurements are stored in
    `model/border_rows.npz`); `predict_*` keeps the final heads for every page as today (spec 1's held-out chances
    are for measurement and scoring).
12. **Task 9's commands.** `frame-model` is a frozen recorded stage: `sfzmaps build frame-model` only checks files.
    The refit is `sfzmaps frame --dev` (fits when stale), recorded by `sfzmaps build --force frame-model`, then
    `sfzmaps build frame`.

## Review Focus

1. **A frame rule the network reads half as map** (2000-digital-su p11: 0.97 at the left, 0.17-0.38 at the right):
   the border bulges out by the rule's width along that half. Expected: the side stays on the rule, untilted, the
   whole rule deleted. Test in Task 6 (`test_a_frame_rule_half_read_as_map_does_not_tilt_the_cut`).
2. **No map region, or ink everywhere.** The network calls the whole page outside, or the page is solid ink.
   Expected: no crash; the frame is the four page edges, each side's certainty the page-edge prior, so the page tops
   the eye list. Test in Task 6 (`test_a_page_read_all_outside_keeps_the_page_and_ranks_first`,
   `test_all_ink_page_does_not_crash`).
3. **Side strips as a corner piece.** The border sits inside the rules all round (offset +22.5 px, the p95). Expected:
   four square corners, no strip-shaped box. Test in Task 4 (`test_side_strips_are_not_a_corner_box`).
4. **A box beside a page-edge corner, off it by blank paper** (1980-1990-zoning p01: inset ~400 px below the top page
   edge, frameless right edge). Expected: a corner box whose inner edges are the inset's map-side rules; only blank
   paper is added. Test in Task 4 (`test_box_off_a_page_edge_corner_by_blank_paper`).
5. **Determinism across worker counts.** Expected: identical outputs and `fits.json` in 1 and 4 processes. Test in
   Task 7 (`test_score_pool_matches_one_process`, kept and run).

---

## File structure

New, in `pipeline/src/sfzmaps/frame/`:

| file | responsibility |
|---|---|
| `spreads.py` | `Family` (1-D Gaussian mixture on a stated scale), `fit_family` (count by held-out likelihood, optional uniform background), `BorderModel` (every measured number, JSON) |
| `border.py` | the network's kept region and its boundary points; `Rect`; the EM rectangle fit |
| `snap.py` | rule lines in the rectangle's frame and their readings; `snap_edge` (candidates and posterior, sides and box edges); a rule's inner edge as a line with a bow; `snap_frame` |
| `corners.py` | corner pieces; square / box / fillet hypotheses, the box region fit, arc candidates, the posterior |
| `measure.py` | a label's geometry (`label_frame`); per training page what the held-out border shows (`page_measure`); `fit_border_model` |

Changed: `geometry.py` (+`CornerBox`, `boxes_mask`; names without users removed), `shape.py` (only `ANGLE_MAX`,
`Params(lam_block)`, `Cut`, `decide`, `_one_region` stay), `run.py`, `__init__.py` (docstring), `pipeline/dvc.yaml`
(regenerated). Deleted: `notches.py`, `paper.py`, `tests/test_frame_notches.py`, `tests/test_frame_paper.py`.
Tests: new `tests/test_frame_{spreads,border,snap,corners,measure}.py`; `tests/synthetic_frame.py` extended;
`tests/test_frame_shape.py` rewritten; `tests/test_frame_run.py`, `tests/test_frame_blocks.py` updated.

---

### Task 1: Measured families (`spreads.py`)

**Files:**
- Create: `pipeline/src/sfzmaps/frame/spreads.py`
- Test: `pipeline/tests/test_frame_spreads.py`

**Interfaces:**
- Produces:
  - `Family(scale: str, weights: tuple[float, ...], means: tuple[float, ...], sds: tuple[float, ...])`, frozen;
    `.logpdf(x: np.ndarray) -> np.ndarray` (on the scale's values; the caller takes logs for "log share");
    `.to_json() -> dict`, `Family.from_json(d) -> Family`; `Family.gaussian(scale, mean, sd)`.
  - `fit_family(values: np.ndarray, groups: np.ndarray, scale: str, background: np.ndarray | None = None) -> tuple[Family, float]`:
    the family and the background share (0.0 without `background`). `groups` are the values' page folds;
    `background[i]` is the uniform "elsewhere" density of value i in the family's units.
  - `BorderModel` (frozen): `point_side, point_box, point_arc, fit_side, fit_box, fit_arc: Family | None`,
    `edge_share: float`, `corner_counts: dict[str, int]` (keys `square`, `box`, `fillet`),
    `box_depth: Family | None`, `radius: Family | None` (both scale `"log share"`), `fitted_on: dict`;
    `.to_json()`, `BorderModel.from_json(d)`. A family with no data is `None` and its corner kind's count is 0.

- [ ] **Step 1: Write the failing tests** (values drawn with `np.random.default_rng(0)`, 4 groups dealt round-robin)

```python
def test_one_gaussian_is_recovered_from_the_measured_side_spread():
    x = rng.normal(1.9, 9.5, 174)                      # quick try: 174 rule sides
    fam, share = spreads.fit_family(x, np.arange(174) % 4, "px")
    assert len(fam.weights) == 1 and share == 0.0
    assert abs(fam.means[0] - 1.9) < 3 * 9.5 / np.sqrt(174)
    assert 0.8 * 9.5 < fam.sds[0] < 1.2 * 9.5

def test_the_measured_tails_take_a_second_component():
    # quick try: p5 -20.4 / p95 +22.5 but p1 -74.0 / p99 +75.1
    x = np.r_[rng.normal(1.9, 9.5, 166), rng.normal(0.0, 60.0, 8)]
    fam, _ = spreads.fit_family(x, np.arange(174) % 4, "px")
    one = spreads.Family.gaussian("px", 1.9, 9.5)
    assert len(fam.weights) >= 2
    assert fam.logpdf(np.array([75.0]))[0] > one.logpdf(np.array([75.0]))[0] + 10

def test_the_elsewhere_share_is_estimated_not_typed():
    x = np.r_[rng.normal(1.9, 9.5, 900), rng.uniform(-2000, 2000, 100)]
    fam, share = spreads.fit_family(x, np.arange(1000) % 4, "px", background=np.full(1000, 1 / 4000))
    assert abs(share - 0.1) < 0.03 and 0.8 * 9.5 < fam.sds[int(np.argmax(fam.weights))] < 1.2 * 9.5

def test_border_model_round_trips_through_json():
    m = _table_model()          # this file's helper: the "Measured values" table as a BorderModel
    assert spreads.BorderModel.from_json(json.loads(json.dumps(m.to_json()))) == m
```

- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_spreads.py -q`. Expected: FAIL (no module).
- [ ] **Step 3: Implement `spreads.py`.** EM for a 1-D Gaussian mixture plus an optional fixed-density uniform
  component; deterministic start (means at the K-quantiles, sds the overall robust sd, equal weights); iterate until
  the log likelihood stops rising at float64 resolution (computational). The count K grows from 1 while the summed
  held-out log likelihood (each group left out in turn, fitted on the rest) rises; no maximum K is typed. Task 2's
  `measured_model()` later builds the same model as `_table_model()`.
- [ ] **Step 4: Run** the same command. Expected: 4 passed.
- [ ] **Step 5: Commit** `frame: measured families (Gaussian mixtures, count by held-out likelihood)`.

---

### Task 2: The network's border and its rectangle (`border.py`)

**Files:**
- Create: `pipeline/src/sfzmaps/frame/border.py`
- Modify: `pipeline/tests/synthetic_frame.py` (add `make_border_page`, `measured_model`)
- Test: `pipeline/tests/test_frame_border.py`

**Interfaces:**
- Consumes: `spreads.Family`, `spreads.BorderModel` (Task 1); `geometry.Canvas`, `geometry.e_along`.
- Produces:
  - `network_kept(p: np.ndarray) -> np.ndarray` (bool): the largest 8-connected region where p0 >= p1 + p2.
  - `border_points(kept: np.ndarray) -> np.ndarray` ((N, 2) float64 page x, y of pixel centres): the kept region's
    outer contour, every px (no holes).
  - `Rect(phi: float, beta: dict[str, float])`: degrees, and per side the `Lines.beta` convention (inward coordinate
    `e` of `geometry.e_along` on `Canvas.page(phi, h, w)`; kept where e - beta >= 0). Methods
    `distances(x, y) -> dict[str, np.ndarray]` (inward signed distance from each side), `ends(side)`.
  - `RectFit(rect: Rect, side_share: dict[str, float], elsewhere_share: float, resp: np.ndarray)` with `resp` the
    (N, 5) responsibilities (top, bottom, left, right, elsewhere).
  - `fit_rectangle(points: np.ndarray, shape: tuple[int, int], family: Family | None) -> RectFit`; `family=None`
    fits one Gaussian spread in the M step (used on labels, Task 5).
  - Test helpers in `synthetic_frame.py`:
    `make_border_page(h, w, phi, offset, border=None, wobble=None, inner_line=None, unruled=(), box=None, arcs=None, stray=None, bow_top=0.0, blocks=False, seed=0) -> (lum, p, truth)`
    (`make_page`'s page and rules; `border[side]` shifts the network's "outside" boundary inward by that many px,
    negative outward over the frame rules; `wobble=(side, depth_px)` calls outside a blank strip whose depth runs
    sinusoidally from 0 to `depth_px` along the side; `inner_line=dict(share_from_edge, length_share, start_share,
    thick, reading)` a printed line inside the map whose px read `reading`; `unruled` sides keep their geometry but no
    ink; `box=dict(corner, du, dv, double=True)` a ruled box at a corner, two parallel 5 px rules 10 px apart on its
    map side; `arcs=dict(radius, rings, gap)` concentric fillet arcs of 4 px; `stray=dict(corner, radius)` a disc of
    "outside" reading at a corner with no ink; `bow_top`, `blocks` as in `make_page`). `truth` has `make_page`'s keys
    plus `called` (the network's class per px), `beta`, and masks or px for what the tests check: `inner_line`,
    `wobble_strip`, `box_inner` (side -> the box edge's offset px), `map_ink`. `measured_model() -> BorderModel`
    from the table above. The test file itself holds `synthetic_points` (border points of a known rectangle with the
    drawn offsets, a box piece and a wobble) and `least_squares_rectangle` (nearest-side least squares).

- [ ] **Step 1: Write the failing tests**

```python
def test_kept_region_is_the_largest_map_region():
    lum, p, tr = make_border_page(900, 1200, 0.0, OFFSETS)
    p[:, 10:30, 10:30] = np.array([0.9, 0.1, 0.0])[:, None, None]     # a map-read island in the margin
    kept = border.network_kept(p)
    assert not kept[10:30, 10:30].any() and (kept == (tr["called"] == 0)).mean() > 0.999

def test_the_rectangle_comes_through_corner_pieces_and_wobbles():
    # border offsets per point drawn from the measured side spread (+1.9, 9.5); a 262 x 281 px box piece at one
    # corner (box depth shares 0.109 / 0.117 of a 2400 px page) and a wobble of depth 22.5 px (p95) on the left
    pts, truth = synthetic_points(phi=1.2, h=1800, w=2400, rng=rng)
    got = border.fit_rectangle(pts, (1800, 2400), measured_model().point_side)
    assert abs(got.rect.phi - 1.2) < 0.05
    assert all(abs(got.rect.beta[s] - truth["beta"][s]) < 1.5 for s in SIDES)   # the family's +1.9 is its mean
    plain = least_squares_rectangle(pts)                # the test's own nearest-side fit, no elsewhere component
    assert max(abs(plain.beta[s] - truth["beta"][s]) for s in SIDES) > 5
    assert abs(got.elsewhere_share - truth["elsewhere_share"]) < 0.05
```

- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_border.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Kept region: `scipy.ndimage.label` (8-connectivity, the package's inside convention);
  contour: `cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_NONE)`. EM per point: side k density
  `family(r_k) / perimeter`, elsewhere `1 / (h w)`; E step responsibilities over the five; M step Gauss-Newton on
  (phi, four betas) minimising the responsibility-weighted negative log likelihood (a mixture family adds nested
  component responsibilities, so each step is a weighted least squares); shares from the responsibilities. Start:
  phi 0, betas at the points' extremes, equal shares; stop when the log likelihood rises by less than its float64
  resolution (computational). No angle bound. With no points, raise `ValueError` (Task 6 handles the empty page).
- [ ] **Step 4: Run.** Expected: 2 passed.
- [ ] **Step 5: Commit** `frame: the network's border and one rectangle fitted by EM`.

---

### Task 3: Sides onto printed rules or the page edge (`snap.py`)

**Files:**
- Create: `pipeline/src/sfzmaps/frame/snap.py`
- Test: `pipeline/tests/test_frame_snap.py`

**Interfaces:**
- Consumes: `border.Rect`, `border.RectFit`, `border.network_kept`, `border.border_points`, `border.fit_rectangle`
  (Task 2); `spreads.BorderModel` (Task 1); `rules.rule_labels`; `geometry.Frame`, `geometry.Lines`.
- Produces:
  - `RuleLine` (frozen): `horizontal: bool`, `cols: np.ndarray` (along, int px in the rect's frame),
    `inner_min: np.ndarray`, `inner_max: np.ndarray` (per column the least and greatest across coordinate of its
    ink), `reading: float` (ink-weighted mean of the network's p1 + p2 over its px), `ink: float`.
  - `rule_lines(labels: tuple[np.ndarray, int], lum: np.ndarray, p_net: np.ndarray, rect: Rect) -> list[RuleLine]`:
    pieces of one family whose across ranges overlap pooled into one line (the quick try's `rule_lines`).
  - `EdgeChoice` (frozen): `kind: str` (`"rule"` or `"page edge"`), `position: float` (across coordinate),
    `line: int | None`, `certainty: float`, `log_odds: float | None` (None with one candidate), `offset: float`,
    `coverage: float`.
  - `snap_edge(fitted: float, inward: int, span: tuple[float, float], lines: list[RuleLine], horizontal: bool, family: Family, edge: float | None, edge_share: float) -> EdgeChoice | None`
    (None: no candidate at all; page edge offered only when `edge` is given).
  - `fit_rule_edge(line: RuleLine, inward: int, span: tuple[float, float]) -> tuple[float, float, float]`: the
    least-squares quadratic (c0, c1, c2) of the line's per-column inner edge over its columns in the span.
  - `snap_frame(fit: RectFit, lines: list[RuleLine], model: BorderModel, shape: tuple[int, int]) -> tuple[Frame, dict[str, EdgeChoice]]`.

**The score** of a candidate (spec 3, decision 2): rule k: `(1 - edge_share) * cov_k * exp(family.logpdf(off_k)) * prod_j (1 - cov_j r_j)`;
page edge: `edge_share * exp(family.logpdf(off_edge)) * prod_j (1 - cov_j r_j)`, the product over same-family lines
j inward of the candidate that overlap the span. `cov` = share of the span's integer columns holding the line's ink;
`off = inward * (fitted - inner)` with `inner` the median over the covered columns of the per-column innermost ink
(`inner_max` for top/left, `inner_min` for bottom/right) and `fitted` the rectangle side (straight, so its median is
its value); the page edge's `inner` is the median over the span of the page border's across coordinate. Posterior =
score / sum; the best wins; `certainty` its posterior; `log_odds` against the runner-up.

**The side** then follows its rule: `fit_rule_edge`'s quadratic converted exactly to the `Frame` side
(`bow = -c2 hw^2`, `slope = c1 + 2 c2 m`, `beta = q(m) - bow`, with `m`, `hw` from `Lines.ends`); the ends depend on
the neighbours' betas, so iterate until the betas repeat exactly (computational). A page-edge side is `offset 0`.
`Frame.phi` is the rectangle's, or 0 when no side is framed. No `TILT_MAX`, `BOW_MAX`, `REACH` or slide.

- [ ] **Step 1: Write the failing tests** (spec cases 1, 2, 3, 4, 7, each its own test). A helper in the test file
  runs `network_kept -> border_points -> fit_rectangle -> rule_lines -> snap_frame` with `measured_model()` and
  returns `(frame, choices, kept_by_frame)`. Pages 1800 x 2400, frame offsets top 81 (0.045 of 1800, the 1964 frame),
  bottom 140, left 180, right 150 px; border offsets drawn from N(+1.9, 9.5) with `default_rng(seed)` unless stated.

```python
def test_a_long_line_inside_the_map_is_not_a_side():                       # spec case 1, the 1964 line
    lum, p, tr = make_border_page(1800, 2400, 0.4, OFFS, border=_drawn(1), inner_line=dict(
        share_from_edge=0.090, length_share=0.414, start_share=0.256, thick=11, reading=0.225))
    fr, ch, kept = _snap(lum, p)
    assert ch["top"].kind == "rule" and abs(_side_px(fr, "top") - tr["offset"]["top"]) <= 1
    assert kept[tr["inner_line"]].all()

def test_a_double_frame_rule_puts_the_side_on_the_inner_rule():         # spec case 2
    # the left border sits at the measured p5 (-20.4 px), nearer the outer bar than the inner rule
    lum, p, tr = make_border_page(1800, 2400, -0.7, OFFS, border={**_drawn(2), "left": -20.4})
    fr, ch, _ = _snap(lum, p)
    assert all(abs(_side_px(fr, s) - tr["offset"][s]) <= 1 for s in SIDES)

def test_a_side_with_no_printed_rule_is_the_page_edge():                # spec case 3, test 1929 p14 left
    lum, p, tr = make_border_page(1800, 2400, 0.0, {**OFFS, "left": 12.0}, border=_drawn(3), unruled=("left",))
    fr, ch, _ = _snap(lum, p)
    assert ch["left"].kind == "page edge" and fr.offset["left"] == 0.0
    assert all(ch[s].kind == "rule" for s in ("top", "bottom", "right"))

def test_a_frameless_page_is_four_page_edges():                         # spec case 4
    lum, p, tr = make_border_page(1800, 2400, 0.0, dict.fromkeys(SIDES))
    fr, ch, kept = _snap(lum, p)
    assert all(ch[s].kind == "page edge" for s in SIDES) and fr.phi == 0.0 and kept.all()

def test_a_wobbly_border_over_blank_paper_keeps_the_side_on_its_rule():  # spec case 7
    lum, p, tr = make_border_page(1800, 2400, 0.9, OFFS, border=_drawn(7), wobble=("left", 22.5))  # p95
    fr, ch, kept = _snap(lum, p)
    assert abs(_side_px(fr, "left") - tr["offset"]["left"]) <= 1 and kept[tr["wobble_strip"]].all()

def test_side_follows_its_rule_bow():
    lum, p, tr = make_border_page(1800, 2400, 0.3, OFFS, border=_drawn(8), bow_top=6.5)   # p95 of |bow| on the training labels
    fr, _, _ = _snap(lum, p)
    assert abs(fr.bow["top"] - 6.5) <= 1
```

  (`_side_px` reads the side's offset at its middle from `Lines.bound`; `_drawn(seed)` draws four offsets from
  N(+1.9, 9.5).)
- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_snap.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `snap.py`** as specified above.
- [ ] **Step 4: Run.** Expected: 6 passed.
- [ ] **Step 5: Commit** `frame: sides onto the printed rule or the page edge by measured posterior`.

---

### Task 4: Corners: square, box or fillet (`geometry.CornerBox`, `corners.py`)

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/geometry.py` (add `CornerBox`, `boxes_mask`)
- Create: `pipeline/src/sfzmaps/frame/corners.py`
- Test: `pipeline/tests/test_frame_corners.py`

**Interfaces:**
- Consumes: Tasks 1-3 (`snap_edge`, `RuleLine`, `RectFit`, `Frame`, `Lines`, `BorderModel`).
- Produces:
  - `geometry.CornerBox(corner: tuple[str, str], phi: float, inner: dict[str, float])`: px with inward
    coordinate `e` (as `e_along` on `Canvas.page(phi, h, w)`) below `inner[s]` for both of the corner's sides are cut;
    `geometry.boxes_mask(boxes: list[CornerBox], shape) -> np.ndarray` (bool, True = cut).
  - `CornerChoice` (frozen): `corner`, `kind` (`"square"`, `"box"`, `"fillet"`), `certainty: float`,
    `log_odds: float | None`, `box: CornerBox | None`, `radius: float` (0 unless fillet).
  - `corner_piece(net_out: np.ndarray, frame: Frame, corner: tuple[str, str]) -> np.ndarray | None`: the 4-connected
    component of the network's outside inside the frame that holds the frame's corner px (None: none there).
  - `fit_box_region(piece: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]`: the depths (A, B)
    maximising the sum over the box of +1 on piece px and -1 elsewhere in the frame (even odds), full resolution over
    the piece's own extent (the optimum never reaches past it).
  - `arc_coverage(ink: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]`: per integer
    radius R, the share of the quarter arc (one angle bin per px of arc length) holding ink with fillet radius
    `rho = a + b + sqrt(2ab)` in [R, R + 1), and the ink-weighted mean network reading there.
  - `decide_corner(corner, frame, fit: RectFit, net_out, points, lum, p_net, lines, model, shape) -> CornerChoice`;
    `decide_corners(...) -> dict[tuple[str, str], CornerChoice]` (all four).

**The decision** (spec 4, decisions 4-6). `a`, `b` are inward distances from the corner's two sides (`Lines`; from
the page's own edge for a page-edge side). No piece: square, certainty 1.0. With a piece, its border points (points 8-adjacent to it),
each weighted 1 / patch px, are scored under each available hypothesis H by
`log prior_H + size_H + sum_b w log(pi_on f_H(d_b) / perimeter + pi_else / (h w))`, with `pi_on`, `pi_else` the
page's EM shares, `d_b` the point's inward distance to H's outline (the two sides, plus the box's two inner edges or
the arc), `f_H` `point_side` near a side and `point_box` / `point_arc` near the corner shape; `prior_H` from
`corner_counts`; `size_H` the `box_depth` density of both depths' log shares, or the `radius` density.
- **box** (available when both inner edges snap to a rule): `fit_box_region` gives the fitted inner edges; each is
  `snap_edge` with `fit_box`, no page edge, span from the corner's side to the box's other edge, decision 2's factor
  included.
- **fillet** (both sides framed, some arc ink): `R_fit` maximises the piece points' fillet likelihood over integer R
  up to the shorter side; candidates are every R with edge score `cov(R)(1 - cov(R+1)) > 0`; score
  `edge(R) * exp(fit_arc.logpdf(R_fit - R)) * prod_{R' > R}(1 - cov(R') r(R'))`; the best R is the radius
  (`Frame.arc[corner]`).
- Posterior over the available hypotheses; `certainty`, `log_odds` as in Task 3.

- [ ] **Step 1: Write the failing tests** (spec cases 5, 6a, 6b and Review Focus 3, 4). Pages 1800 x 2400 (long side
  2400), sides as in Task 3, border offsets drawn from N(+1.9, 9.5). A helper runs Task 3's `_snap` then
  `decide_corners`.

```python
def test_a_corner_box_edge_lies_on_the_rule_nearer_the_map():             # spec case 5, the 1980 case
    # 0.109 x 2400 = 262 px by 0.117 x 2400 = 281 px (1960/1's inset); double rule on its map side
    lum, p, tr = make_border_page(1800, 2400, 0.5, OFFS, border=_drawn(5),
                                  box=dict(corner=("bottom", "right"), du=262, dv=281, double=True))
    ch = _corners(lum, p)[("bottom", "right")]
    assert ch.kind == "box"
    assert all(abs(_box_edge_px(ch.box, s) - tr["box_inner"][s]) <= 1 for s in ("bottom", "right"))

def test_a_fillet_lies_on_the_innermost_printed_arc():                     # spec case 6, fillet
    # radius 0.0437 x 2400 = 105 px (p50 236 px on 5,400 px pages); a second ring 10 px nearer the corner
    lum, p, tr = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(6), arcs=dict(radius=105, rings=2, gap=10))
    got = _corners(lum, p)
    assert all(c.kind == "fillet" and abs(c.radius - 105) <= 1 for c in got.values())

def test_a_square_corner_with_a_stray_outside_reading_stays_square():     # spec case 6, square
    lum, p, tr = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(9),
                                  stray=dict(corner=("top", "left"), radius=22.5))   # p95 offset
    assert _corners(lum, p)[("top", "left")].kind == "square"

def test_side_strips_are_not_a_corner_box():                               # Review Focus 3
    lum, p, tr = make_border_page(1800, 2400, 0.2, OFFS, border=dict.fromkeys(SIDES, 22.5))
    assert all(c.kind == "square" for c in _corners(lum, p).values())

def test_box_off_a_page_edge_corner_by_blank_paper():                      # Review Focus 4, 1980-1990-zoning p01
    # top and right page edges; the inset 0.195 x 2400 by 0.243 x 2400 px, 0.079 of the page (403 / 5100) below
    # the top edge, blank paper between
    lum, p, tr = make_border_page(1800, 2400, 0.0, {**OFFS, "top": None, "right": None}, border=_drawn(10),
                                  box=dict(corner=("top", "right"), du=468, dv=583, double=False, below=142))
    ch = _corners(lum, p)[("top", "right")]
    assert ch.kind == "box" and all(abs(_box_edge_px(ch.box, s) - tr["box_inner"][s]) <= 1 for s in ("top", "right"))
    assert not geometry.boxes_mask([ch.box], lum.shape)[tr["map_ink"]].any()
```

- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_corners.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** `CornerBox`, `boxes_mask` and `corners.py` as above (`make_border_page` gains `below`
  for the last test).
- [ ] **Step 4: Run** `tests/test_frame_corners.py` and `tests/test_frame_snap.py`. Expected: all pass.
- [ ] **Step 5: Commit** `frame: corners as square, legend box or fillet by measured likelihood`.

---

### Task 5: What the training frames measure (`measure.py`)

**Files:**
- Create: `pipeline/src/sfzmaps/frame/measure.py`
- Test: `pipeline/tests/test_frame_measure.py`

**Interfaces:**
- Consumes: Tasks 1-4; `data.load_label`; `run.chances` is not imported (callers pass `p_net`).
- Produces:
  - `LabelFrame` (frozen): `rect: Rect`, `edge: dict[str, bool]` (the side is the page edge: its label points lie on
    the page border, x = 0 or w, y = 0 or h, as label rule 5 draws it), `corners: dict[tuple, CornerLabel]` with
    `CornerLabel(kind: str, box: CornerBox | None, radius: float)`.
  - `label_frame(polygon: list[tuple[float, float]], shape: tuple[int, int]) -> LabelFrame`: rectangle by
    `fit_rectangle(points, shape, None)` on the densified outline; each corner's kind by BIC on the label's vertices
    (decision 8).
  - `PageMeasure` (dataclass): `sid`, `fold: int`, `shape`, `label: LabelFrame`, `points: np.ndarray` (float32),
    `part: np.ndarray` (int8 per point: 0 side, 1 box edge, 2 arc), `resid: np.ndarray` (float32, signed inward
    distance to the label outline), `outline_len: float`, `pieces: dict[corner, (origin, bool crop)]` for labelled box
    and fillet corners.
  - `page_measure(sid, fold: int, p_net: np.ndarray, polygon, lum: np.ndarray) -> PageMeasure` (one page, a worker).
  - `fit_border_model(measures: list[PageMeasure]) -> BorderModel`: pass 1, the `point_*` families from the residuals
    (background density `outline_len / (h w)`, groups = folds); pass 2, per page `fit_rectangle` with `point_side`
    and per side the fitted side minus the labelled side (median over the span) for framed sides -> `fit_side`;
    per labelled box / fillet corner `fit_box_region` / `R_fit` on the stored piece -> `fit_box`, `fit_arc`;
    `edge_share`, `corner_counts`, `box_depth`, `radius` from the labels; `fitted_on` counts.
  - `save_measures(path, measures)`, `load_measures(path) -> list[PageMeasure]` (one `.npz`).

- [ ] **Step 1: Write the failing tests**

```python
def test_label_frame_reads_square_box_fillet_and_page_edges():
    poly = synthetic_label(2400, 1800, phi=0.5, offsets=OFFS, top_left="fillet", r=105,
                           bottom_right=("box", 262, 281), right_page_edge=True)     # vertices every ~30 px on arcs
    lf = measure.label_frame(poly, (1800, 2400))
    assert lf.edge == {"top": False, "bottom": False, "left": False, "right": True}
    assert lf.corners[("top", "left")].kind == "fillet" and abs(lf.corners[("top", "left")].radius - 105) <= 1
    assert lf.corners[("bottom", "right")].kind == "box"
    assert lf.corners[("top", "right")].kind == lf.corners[("bottom", "left")].kind == "square"

def test_label_bow_points_are_not_a_fillet():
    poly = synthetic_label(2400, 1800, phi=0.0, offsets=OFFS, bow_points=6.5)          # rule 8 points, bow p95
    assert all(c.kind == "square" for c in measure.label_frame(poly, (1800, 2400)).corners.values())

def test_border_model_recovers_the_drawn_spreads():
    # 12 synthetic labelled pages in 4 folds, border offsets drawn per side from N(+1.9, 9.5)
    ms = [measure.page_measure(sid, k % 4, p, poly, lum) for k, (sid, lum, p, poly) in enumerate(_pages(12))]
    m = measure.fit_border_model(ms)
    assert abs(m.fit_side.means[0] - 1.9) < 3 * 9.5 / np.sqrt(48) and 0.6 * 9.5 < m.fit_side.sds[0] < 1.4 * 9.5
    assert m.edge_share == pytest.approx(_edge_sides(12) / 48)
    assert m.corner_counts == _drawn_corner_counts(12)

def test_measures_round_trip(tmp_path):
    sid, lum, p, poly = _pages(1)[0]
    ms = [measure.page_measure(sid, 0, p, poly, lum)]
    measure.save_measures(tmp_path / "m.npz", ms)
    assert measure.fit_border_model(measure.load_measures(tmp_path / "m.npz")) == measure.fit_border_model(ms)
```

- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_measure.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `measure.py`.** Families with no data are `None` (their corner kind then has count 0 and is
  never chosen). Measures pages one at a time in the caller's worker; `fit_border_model` runs in the caller.
- [ ] **Step 4: Run.** Expected: 4 passed.
- [ ] **Step 5: Commit** `frame: measure the border's spreads, page edges and corners on the training frames`.

---

### Task 6: The decision (`shape.decide`), old search removed

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/shape.py` (rewrite), `pipeline/src/sfzmaps/frame/geometry.py` (remove
  `TILT_MAX`, `ARC_MARGIN`, `END_CORNERS`, `side_view` and anything else left without a user)
- Delete: `pipeline/src/sfzmaps/frame/notches.py`, `pipeline/src/sfzmaps/frame/paper.py`,
  `pipeline/tests/test_frame_notches.py`, `pipeline/tests/test_frame_paper.py`
- Test: `pipeline/tests/test_frame_shape.py` (rewrite), `pipeline/tests/test_frame_blocks.py` (Params and the one
  `shape.decide` call)

**Interfaces:**
- Consumes: Tasks 1-4; `blocks.candidates`, `blocks.accept`; `decide.Decision`, `decide.decide`; `rules`.
- Produces:
  - `shape.ANGLE_MAX = 2.5` (comment: read only by `rules._angles`, issue 72), `Params(lam_block: float)`.
  - `Cut` (dataclass): `frame: Frame`, `boxes: list[CornerBox]`, `blocks: list[blk.Block]`,
    `sides: dict[str, EdgeChoice]`, `corners: dict[tuple, CornerChoice]`, `rect: Rect`, `elsewhere_share: float`;
    `.least() -> tuple[str, float | None, float]` (the least certain side or corner by `log_odds`, then certainty).
  - `decide(p_net, p_learned, lum, model: BorderModel, params: Params, bounds: BlockBounds, maps: int = 1, labels=None, timing: dict | None = None) -> tuple[Decision, Cut | None]`:
    `maps > 1`: `decide.decide(rules.share(p_net, lum, labels), lum, maps)`, Cut None. Otherwise: kept region,
    points, rectangle, rule lines, sides, corners; `K = frame.mask & ~boxes_mask`; blocks
    `blk.candidates(rules.share(p_learned), cost_field(...), K, frame, bounds)` then `blk.accept(..., params.lam_block)`;
    `_one_region`; `Decision(outside, removed, 0.0, dropped_ink, removed_ink)`. No kept region: the four page edges,
    each side `EdgeChoice("page edge", certainty=model.edge_share, log_odds=None)`. `timing` gets seconds per step.

- [ ] **Step 1: Rewrite `tests/test_frame_shape.py`** (old search tests go; these stay or are new):

```python
def test_1964_like_page_keeps_the_ocean_band_upright():          # goal 2, on one page: line + double rule + blocks
    lum, p_net, tr = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(11), blocks=True,
                                      inner_line=dict(share_from_edge=0.090, length_share=0.414, start_share=0.256,
                                                      thick=11, reading=0.225))
    dec, cut = shape.decide(p_net, _learned(p_net, lum), lum, measured_model(), PARAMS, BOUNDS)
    assert abs(cut.frame.phi) < 0.05 and ((~dec.deleted) ^ (tr["cls"] == 0)).mean() < 0.002
    # _learned: learned.apply with the measured curve of today's test, Chances(rule=(-6.03, 2.17, 1.46), ink=(0.16, 1.0))

def test_decision_is_one_region_with_only_block_holes(): ...      # kept from today, on the new decide
def test_multi_map_page_keeps_the_per_pixel_decision():
    dec, cut = shape.decide(p, p, lum, measured_model(), PARAMS, BOUNDS, maps=2)
    want = pixel.decide(rules.share(p, lum), lum, 2)
    assert cut is None and (dec.outside == want.outside).all() and (dec.removed == want.removed).all()

def test_a_frame_rule_half_read_as_map_does_not_tilt_the_cut():  # Review Focus 1 (2000-digital-su p11 readings)
    ...  # right half of the top rule read [0.8, 0.18, 0.02]
    assert abs(cut.frame.phi) <= 0.05 and abs(cut.frame.tilt["top"]) <= 0.05 and dec.deleted[rule].all()

def test_a_page_read_all_outside_keeps_the_page_and_ranks_first():  # Review Focus 2
    lum, _, _ = make_border_page(900, 1200, 0.0, OFFS)
    p = np.broadcast_to(np.array([0.1, 0.9, 0.0], np.float32)[:, None, None], (3, 900, 1200)).copy()
    dec, cut = shape.decide(p, p, lum, measured_model(), PARAMS, BOUNDS)
    assert not dec.outside.any() and all(cut.sides[s].certainty == measured_model().edge_share for s in SIDES)

def test_all_ink_page_does_not_crash(): ...                       # kept
def test_frameless_page_only_loses_its_blocks(): ...             # kept, new signature
```

  In `tests/test_frame_blocks.py`: `Params(lam_block=...)`; `test_ink_read_mostly_map_is_not_a_box` calls the new
  `decide`.
- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_shape.py tests/test_frame_blocks.py -q`.
  Expected: FAIL (old `decide`).
- [ ] **Step 3: Implement** the new `shape.py`; delete `notches.py`, `paper.py` and their tests; prune
  `geometry.py`. `grep -rn "notches\|paper\.\|lam_notch\|TILT_MAX\|BOW_MAX\|ARC_MAX\|REACH\|NOTCH_\|REFIT_\|frame_search\|side_ink_left" pipeline/src pipeline/tests`
  shows hits only in `run.py` and `test_frame_run.py` (Task 7).
- [ ] **Step 4: Run** the Step 2 command plus `tests/test_frame_snap.py tests/test_frame_corners.py tests/test_frame_rules.py`.
  Expected: all pass; `git diff --stat main -- pipeline/src/sfzmaps/frame/rules.py pipeline/src/sfzmaps/frame/blocks.py`
  empty.
- [ ] **Step 5: Commit** `frame: decide from the network's border; the staged search, notches and the slide removed`.

---

### Task 7: The run: model, scores, pages (`run.py`)

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/run.py`, `pipeline/src/sfzmaps/frame/__init__.py` (docstring),
  `pipeline/dvc.yaml` (regenerated), `pipeline/README.md` (only lines that describe the frame decision, if any)
- Test: `pipeline/tests/test_frame_run.py`

**Interfaces:**
- Consumes: Tasks 1-6.
- Produces:
  - `PARAMS = shape.Params(lam_block=1e3)`; `BORDER_ROWS = "border_rows.npz"` under `model/`, listed by
    `model_files`.
  - `PageJob` gains `border: spreads.BorderModel`; `_load(job) -> (lum, p_net, p_learned, labels)`.
  - `fit_border(train, dev, temperature, folds, out) -> dict` (`page_measure` on `PROCESSES` workers, one log line
    per page, `save_measures`, `fit_border_model`): `model.json["border"]`. `fit` calls it after `fit_chances`; a
    model current but for `"border"` gets only it (as the chances path today); `model_stale` names a missing
    `"border"`.
  - `score_dev`: per fold, `fit_border_model` on the other folds' stored measures (decision 11). `score_test`,
    `predict_all`, `predict_series`: the stored model's border.
  - `outline.json` `"shape"`: `{"frame", "boxes", "blocks", "sides", "corners"}` (each side and corner with kind,
    certainty, log_odds); `fits.json` the same via `fit_json(cut)`.
  - `pages.json` rows: `sides`, `corners`, `least` (what, log_odds, certainty), `dropped_ink`, `removed_ink`,
    `blocks`, `seconds`; `rank_pages(rows)` ascending by the least `log_odds` (None first), then certainty, then
    larger `dropped_ink` first; each row its `rank`.

- [ ] **Step 1: Update the tests.** `_pixel_shape` and the stubs take the new signature and return `(Decision, None)`.
  Rewrite `test_pages_rank_by_side_ink_then_dropped` as:

```python
def test_pages_rank_by_their_least_certain_side_or_corner():
    rows = [_row("0", -1.0, 0.9, 5.0), _row("1", 4.0, 0.99, 0.0), _row("2", -1.0, 0.9, 9.0), _row("3", None, 0.15, 7.0)]
    assert [r["sheet"] for r in run.rank_pages(rows)] == ["3", "2", "0", "1"]
```

  Add `test_fit_adds_the_border_to_a_current_model_without_retraining` (as the chances test: delete `"border"`,
  `model_stale` names it, refit trains no head and keeps heads and dev logits byte-equal, `"border"` back) and
  `test_dev_scores_use_a_border_model_without_the_scored_fold` (spy on `measure.fit_border_model`: each fold's call
  excludes that fold's pages). In `test_dev_and_test_pages_use_the_learned_chances`, assert the stub receives
  `p_net == run.chances(...)` and `p_learned == learned.apply(...)`, and `PROB_FILE` holds `p_learned`.
  `test_model_files_are_every_file...` includes `BORDER_ROWS`.
- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_run.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the wiring; update the module docstrings of `run.py` and `__init__.py` to the new
  decision; `grep -n "notch\|on_paper\|lam_notch\|side ink" pipeline/README.md` and fix any hit; regenerate
  `pipeline/dvc.yaml` with `cd pipeline && uv run sfzmaps build --write-dvc-yaml`.
- [ ] **Step 4: Run** `cd pipeline && uv run pytest tests/test_frame_run.py tests/test_frame_look.py tests/test_build.py -q`.
  Expected: all pass (`test_score_pool_matches_one_process` included: Review Focus 5).
- [ ] **Step 5: Commit** `frame: the run stores the measured spreads and ranks pages by certainty`.

---

### Task 8: Every page, read-only, for the owner's eye

No change to the package, nothing under `pipeline/data`. A throwaway script writes its outputs outside the repo.
Data, read-only: the frame data (model, dev logits, features, today's cuts and scores) and the scans of a checkout
that has them; labels from `pipeline/inputs/frame-labels{,-test}`. Pass every path explicitly
(`data.page_path(..., work=...)`): the module defaults are bound at import. CPU only, 4 processes.

- [ ] **Step 1: Measure.** For every training sheet with W dev logits and a label here (expect W's 51; the 3 new
  training labels have none and are decided as ordinary pages), `page_measure` on its dev chances (W's temperature),
  folds from W's `model.json`. `fit_border_model` on all (for non-training pages) and per fold (for each training
  page's own cut). Write `$S/border_model.json`; print `fit_side` beside the quick try (+1.9 / 9.5 px), `edge_share`
  beside 30/204, `corner_counts` beside 72 fillets / 3 boxes, and each family's count of components.
- [ ] **Step 2: Decide every map page** (369 by `page_kinds.csv`): training sheets on their dev chances with their
  fold's model; all others with W's final heads and the full model; blocks with W's learned chances and bounds. Per
  page write `$S/pages/<series>/<sheet>.png` (the new deletion, 1-bit) and `.json` (sides, corners, kept share new
  and today, seconds).
- [ ] **Step 3: Contact sheets**, `$S/sheets/<series>-<k>.jpg`, every page of the series: the scan in grey, the
  part the new cut deletes shaded, today's cut cyan and the new cut magenta, 7 px lines, each tile captioned with its
  sheet, kept share today / new and its least certain side or corner; each sheet under 8,000 px a side (several per
  series where needed), titled "RESULT, not a training image: <series> (k of n). Cyan: today's cut. Magenta: new
  cut (the network's border, then straight printed lines). Shaded: cut away by the new cut." Also the five new
  labels drawn on their scans, `$S/labels/*.jpg`, titled "HAND-DRAWN LABEL (training image), not a result".
- [ ] **Step 4: The eye list**, `$S/least-certain.txt`: every page by `rank_pages`, with what is least certain.
- [ ] **Step 5: Checks to report** (not to choose anything): 1964 sheet 4 (`1964/20180102105639444-p05`) kept
  share (expect about 72-73%), angle, no slit; the six quick-try pages' kept shares beside the quick try's; on 1935
  p13 (training) and test 1935 p12 and 1948/6a, which rule each side took and its distance from the labelled side;
  `scores.split_scores` pooled on the training (held out) and test pages beside W's `dev` and `test` `scores.json`;
  seconds per page (max beside today's 17-23 s).
- [ ] **Step 6: Stop.** Report to the coordinator: the contact sheet paths, the eye list's top 20, Step 5's numbers.
  **The coordinator shows the owner the contact sheets and waits for his look before Task 9.** Fixes he asks for
  come back as new tasks before Task 9.

---

### Task 9: Refit and the `frame` stage (after the owner's look)

On this branch only, after the owner's word. `$0`, GPU one process at a time.

- [ ] **Step 1: Preconditions.** `pgrep -fl "sfzmaps"` shows no build or frame run; the detector's GPU lock file
  and `pgrep -fl "python.*mps"` show no other GPU process (wait, do not break a lock). `pipeline/data` set up for
  this checkout by `pipeline/scripts/worktree-data.sh` (never link another checkout's `data/work` or `data/out`).
  `cd pipeline && pixi run uv run sfzmaps build --help` and
  `SFZMAPS_MAX_USD=0 pixi run uv run sfzmaps build --dry-run frame-model frame`: the dry run lists no `edition-*`,
  `period-*` or stage after `frame`; if it does, stop and report.
- [ ] **Step 2: Refit** (labels changed, so the model is stale): `SFZMAPS_MAX_USD=0 pixi run uv run sfzmaps frame --dev`
  (heads with the three new training labels, temperature, learned chances, the measured border; then the dev scores),
  then `SFZMAPS_MAX_USD=0 pixi run uv run sfzmaps frame --test`. Report both pooled lines beside W's.
- [ ] **Step 3: Record and cut.** `SFZMAPS_MAX_USD=0 pixi run uv run sfzmaps build --force frame-model`, then
  `SFZMAPS_MAX_USD=0 pixi run uv run sfzmaps build frame`. Nothing after `frame` is rebuilt.
- [ ] **Step 4: Commit** `pipeline/dvc.lock` if the build recorded it (`git status` shows only it; no
  `pipeline/data`), after `pgrep` shows no build running. Message `frame: refit with the new labels and cut the
  placed series from the network's border`. No push.
- [ ] **Step 5: Report** the `frame` stage's series mosaics (`data/frame/look/`) paths and the dev/test pooled lines.
