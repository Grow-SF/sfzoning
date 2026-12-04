# One Frame Per Year Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Each year's map sheets share one frame size, corner style and fillet radius, inferred jointly from all the
year's sheets, so a sheet whose network edge spilled still takes its printed frame.

**Architecture:** The per-page side step keeps every candidate's score, with the network's edge now allowed to be off
(a measured uniform component). A new module `year.py` infers each series' frame size (W, H) on a grid from every
sheet's candidate pairs, with a per-sheet "does not share" exception; each sheet then takes its pair given the year.
Corner evidence, computed on those sides, is pooled over the sharing sheets into one style and radius per year. Stage
`frame` runs this in passes inside `run.predict_series`.

**Tech Stack:** Python 3, numpy, scipy (`scipy.stats.t`, `scipy.special`), pytest; `uv run` in `pipeline/`.

**Spec:** `docs/superpowers/specs/2026-12-03-frame-year-level-design.md` (extends
`docs/superpowers/specs/2026-12-03-frame-from-network-border-design.md`; both bind).

## Global Constraints

- No threshold, window, bound, penalty or "widened by" factor typed by hand in the frame decision; every number is
  measured on the training frames (`BorderModel`) or is computational (grid resolution, iteration), and says so.
- One method for every map: no per-series code path or number. The year's frame is inferred from each series' pages.
- The test frames never fit or choose anything. Dev scoring of a held-out sheet infers its year without any sheet of
  its own fold.
- A side is a printed rule or the page edge; never blank paper.
- Never refit from the year's own first cuts (no second pass that learns from its own solve).
- Commands: `cd pipeline && uv run pytest tests/<file> -q`; any `sfzmaps` command with `SFZMAPS_MAX_USD=0`; never run
  or force `edition-*` or `period-*` stages; never run `sfzmaps build` in this plan.
- Never commit `pipeline/data`; never write, commit or build in the `placement-one-process` worktree (read only).
- Never read, print or commit `pipeline/.env`, `site/.env.local` or any token.
- No push, no PR, no merge.
- CPU work: at most 4 processes, one thread each; kill every worker you start before you finish.
- Pictures for the owner: whole pages (no zooms), thick bright lines, under 8,000 px a side, titled "RESULT, not a
  training image"; no scores against the tracings.

## Review Focus

1. A series with one decidable map page (or one sharing sheet): the year step must give that sheet exactly its
   per-page choice (Task 3 test).
2. A sheet whose only candidates on an axis are page edges (both sides censored): it constrains W only from below and
   must not crash or pull W down (Task 3 test).
3. Pages of different sizes in one series (1948): sizes stay in px, the corner radius is pooled as a share of each
   page's long side (Task 4 test).
4. Several-map pages and no-map-region pages are left out of the year; a series where every page is left out decides
   every page as before (Task 6 test).
5. Determinism: the same result whatever the pool's completion order (the year's inputs sorted by sheet id; Task 6
   test).

---

### Task 1: Measured numbers for the year (`measure.py`, `spreads.py`)

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/spreads.py` (`BorderModel` fields, json), `pipeline/src/sfzmaps/frame/measure.py`
  (`fit_border_model`)
- Test: `pipeline/tests/test_frame_measure.py`, `pipeline/tests/test_frame_spreads.py`

**Interfaces:**
- Produces, on `BorderModel` (all with defaults so an older `model.json` still loads; `to_json`/`from_json` carry
  them):
  - `side_off: float` — the share of the uniform "network's edge says nothing here" component of `fit_side`, from
    `spreads.fit_family(side_v, side_g, "px", background=1 / extent)` where `extent` is the page's size across that
    side (height for top/bottom, width for left/right) of each value's page. `fit_side` is that call's family.
  - `year_size: Family | None` — the sheet-to-sheet spread of a year's frame size (px): over the labelled training
    frames, per series with two or more sheets having both sides of an axis on rules, each size's residual about its
    series' mean on that axis times sqrt(n/(n-1)) (n that series' count on that axis); widths and heights pooled;
    `fit_family(residuals, folds, "px")`. None with no such series.
  - `free_width: Predictive | None`, `free_height: Predictive | None` — `Predictive.of` of log(frame width / page
    width) and log(frame height / page height) over the labelled frames with both sides of that axis on rules.
  - `exception_share: float` — (0 + 1/2) / (labelled frames + 1): the labels hold no sheet that differs from its
    year's frame (Jeffreys predictive, as `edge_share`).
  - `fitted_on` gains the counts behind each (series used, values).
- A labelled frame's size on an axis: the distance between its two labelled sides along its own rectangle (use the
  label's `rect` the way `measure` already does for `fit_side`).

- [ ] **Step 1: Write the failing tests**

```python
def test_fit_side_has_a_measured_off_share(measures):
    m = measure.fit_border_model(measures)
    assert 0.0 < m.side_off < 1.0

def test_year_size_is_the_spread_within_series(synthetic_series_measures):
    # two series, frames 1000x800 +- 3 px and 2000x1500 +- 3 px: the spread is a few px, not the 1000 px between
    m = measure.fit_border_model(synthetic_series_measures)
    assert max(m.year_size.sds) < 20

def test_year_size_leaves_out_page_edge_axes(synthetic_series_measures_with_edge):
    m = measure.fit_border_model(synthetic_series_measures_with_edge)
    assert m.fitted_on["year_size"]["values"] == EXPECTED_RULED_VALUES

def test_border_model_json_round_trip_with_year_fields():
    m = ...  # a BorderModel with every new field set
    assert spreads.BorderModel.from_json(m.to_json()) == m

def test_old_model_json_loads_without_year_fields():
    d = ...  # a BorderModel json without the new keys
    m = spreads.BorderModel.from_json(d)
    assert m.side_off == 0.0 and m.year_size is None
```

  Build the synthetic measures with the helpers `test_frame_measure.py` already uses (extend them with a series name
  and page shape where they lack one).
- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_measure.py tests/test_frame_spreads.py -q`.
  Expected: the new tests FAIL.
- [ ] **Step 3: Implement** the fields and the fits above.
- [ ] **Step 4: Run** the same command. Expected: all pass.
- [ ] **Step 5: Measure on the real training frames and print, before anything else is built.** From the Task 8
  scratch harness's inputs (read-only W =
  `/Users/sbuss/workspace/sfzoning/.claude/worktrees/placement-one-process/pipeline/data/frame`, its
  `model/border_rows.npz` via `measure.load_measures` or the harness `$S/run_all.py` `_fit_job` path), fit the model
  and print `side_off`, `fit_side`, `year_size` (with the series and values it used), `free_width`, `free_height`,
  `exception_share`. Write them to the task report. Do not write under any `pipeline/data`.
- [ ] **Step 6: Commit** `frame: measure the year's frame spread, the free size and the network-off share`.

---

### Task 2: Every side candidate, and the network's edge may be off (`snap.py`)

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/snap.py`
- Test: `pipeline/tests/test_frame_snap.py`

**Interfaces:**
- Consumes: `BorderModel.side_off` (Task 1).
- Produces:
  - `@dataclass(frozen=True) class Candidate: kind: str ("rule" | "page edge"); inner: float (as EdgeChoice.position);
    line: int | None; coverage: float; offset: float; score: float` (the candidate's log score, as `snap_edge` sums
    it today, with the mixture below).
  - `side_candidates(fitted, inward, span, lines, horizontal, family, edge, edge_share, off_share, extent) ->
    list[Candidate]`: every candidate `snap_edge` scores today, in the same order. The distance term is
    `logaddexp(log1p(-off_share) + family.logpdf(off), log(off_share) - log(extent))` (with `off_share` 0 it is
    today's term exactly).
  - `snap_edge(...)` gains `off_share: float = 0.0, extent: float = 1.0` and is `side_candidates` plus today's choice
    (posterior, log odds, the all-impossible fallback) unchanged.
  - `spacing(a: Candidate, b: Candidate, side_a: str, rect: Rect) -> float`: the distance in px between the frame
    lines of two opposite sides' candidates (left/right, or top/bottom) along `rect`'s own axis.
  - `candidates_of(fit: RectFit, lines, model, shape) -> dict[str, list[Candidate]]`: each side's list as
    `snap_frame` offers them (span, page edge, `model.fit_side`, `edge_share`, `side_off`, extent across the side).
  - `snap_frame(fit, lines, model, shape, chosen: dict[str, EdgeChoice] | None = None)`: with `chosen`, each side
    takes that choice instead of its own argmax; everything after (the rule follow, the neighbour loop, the page-edge
    fallback) as today.

- [ ] **Step 1: Write the failing tests**

```python
def test_candidates_reproduce_todays_choice(...):  # off_share 0: argmax of the list == snap_edge's choice, bit-equal
def test_full_rule_far_from_the_network_edge_is_within_reach():
    # fit_side N(0, 10); off_share 0.01; extent 3300. A rule covering 99% of the side 250 px inward of the fitted
    # side, the page edge 294 px outward: the rule's score is above the page edge's
def test_spacing_of_page_edges_is_the_page_size():
    # upright rect on a (500, 800) page: spacing(left edge, right edge) == 800, top/bottom == 500
def test_snap_frame_takes_the_chosen_sides(...):  # chosen = each side's runner-up: the frame sits on those lines
```

- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_snap.py -q`. Expected: new tests FAIL.
- [ ] **Step 3: Implement.** `snap_frame` without `chosen` passes `model.side_off` and the extent to `snap_edge`, so
  the per-page method uses the mixture too.
- [ ] **Step 4: Run** `cd pipeline && uv run pytest tests/test_frame_snap.py tests/test_frame_shape.py -q`. Expected:
  all pass (shape tests whose fixed numbers move only through `side_off` are updated, each named in the report).
- [ ] **Step 5: Commit** `frame: every side candidate scored, the network's edge allowed to be off`.

---

### Task 3: The year's frame size (`year.py`, new)

**Files:**
- Create: `pipeline/src/sfzmaps/frame/year.py`
- Modify: `pipeline/src/sfzmaps/frame/spreads.py` (`Family.logsf`, `Predictive.logsf`)
- Test: `pipeline/tests/test_frame_year.py`

**Interfaces:**
- Consumes: `snap.Candidate`, `snap.spacing` (Task 2); `BorderModel.year_size`, `free_width`, `free_height`,
  `exception_share` (Task 1).
- Produces:
  - `Family.logsf(x)` (log P(X > x)) and `Predictive.logsf(x)` (d = 1 only) in `spreads.py`.
  - `@dataclass class AxisPairs: d: np.ndarray; q: np.ndarray; censored: np.ndarray; a: np.ndarray; b: np.ndarray`
    (spacing, pair score, either side a page edge, the two candidates' indices).
  - `@dataclass class SheetSides: sid: tuple; shape: tuple[int, int]; cands: dict[str, list[Candidate]];
    width: AxisPairs; height: AxisPairs` and `sheet_sides(sid, shape, cands, rect) -> SheetSides`.
  - `@dataclass class SheetYear: shares: float (P(shares | data)); sides: dict[str, EdgeChoice] | None` (None:
    exception, the sheet keeps its per-page choice).
  - `@dataclass class Year: w: float; h: float; w_sd: float; h_sd: float (posterior mode and sd);
    sheets: dict[tuple, SheetYear]`.
  - `infer_year(sheets: list[SheetSides], model: BorderModel) -> Year`.
- The model (spec section 2): per sheet, per axis, A(W) = logsumexp over pairs of q + log f(d - W) for uncensored
  pairs and q + log f.sf(d - W) for censored ones; A' the same with the free density on the sheet's page
  (log Predictive(log(d / P)) - log d, censored: its logsf at log(d / P)); sheet term
  logaddexp(log(1 - e) + A(W) + B(H), log(e) + A' + B'); the year's log posterior = sum over sheets (flat over the
  grid). (W, H) grid: from the least to the largest pair spacing over all sheets, step half the smallest sd of
  `year_size` (computational); assert in a test that halving the step changes no sheet's choice on the fixtures.
  P(shares) per sheet: integrate its two terms over the year's posterior with that sheet's own term divided out
  (the year as the other sheets see it); a sharing sheet takes, per axis, the pair maximising q + the integrated
  log f term; its `EdgeChoice` certainty is that pair's posterior among the axis's pairs and log odds against the
  runner-up pair (as `snap_edge` reports a side's).

- [ ] **Step 1: Write the failing tests** (synthetic `SheetSides` built directly, no images):

```python
def test_all_sheets_share_the_same_frame():          # 6 sheets, each a ruled pair at 1000 +- 2 px: w ~ 1000, all share
def test_spilled_sheet_takes_the_years_pair():
    # 5 sheets as above; sheet 6's best per-page pair is 1300 px apart (page edges, scores ahead by 19 nats as the
    # trace measured) but it has a ruled pair at 1001 px: sheet 6 shares and takes the 1001 px pair
def test_odd_sheet_is_an_exception():                 # sheet 6 has no pair within 300 px of 1000: shares < 0.5, sides None
def test_censored_pairs_bound_from_below_only():      # a sheet with only page-edge pairs at 950: w stays ~1000
def test_one_sheet_year_gives_its_own_choice():       # Review Focus 1
def test_only_page_edges_on_an_axis_does_not_crash(): # Review Focus 2
def test_grid_step_halving_changes_no_choice():
def test_family_and_predictive_logsf_match_scipy():
```

- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_year.py tests/test_frame_spreads.py -q`.
  Expected: new tests FAIL.
- [ ] **Step 3: Implement** `year.py` and the two `logsf`.
- [ ] **Step 4: Run** the same command. Expected: all pass.
- [ ] **Step 5: Commit** `frame: the year's frame size from every sheet's side candidates`.

---

### Task 4: One corner style and radius per year (`corners.py`)

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/corners.py`
- Test: `pipeline/tests/test_frame_corners.py`

**Interfaces:**
- Consumes: `year.Year` (Task 3) only through the sheets' P(shares).
- Produces:
  - `@dataclass class PageCorners: ev: dict; L: float; e_sq: float; joint_u: np.ndarray` — a page's corner evidence:
    the per-corner `_CornerEvidence`, its long side, its square-page log evidence and its rounded-page log evidence
    over the shared grid `U_GRID` of u = log(R / L) (computational: steps no coarser than 1 px at the largest page's
    largest radius), the radius prior not yet added.
  - `corner_evidence(frame, fit, net_out, points, lum, p_net, lines, model, shape) -> PageCorners`.
  - `@dataclass class YearCorners: p_round: float; post_u: np.ndarray | None` and
    `year_corners(pages: list[PageCorners], model) -> YearCorners`: log P(style) + the summed page evidences (sharing
    sheets only, chosen by the caller), with `model.radius`'s prior over u added once.
  - `decide_corners(..., year: YearCorners | None = None)`: with `year`, the page style probability and the radius
    posterior are the year's (R = exp(u) L on this page); per corner kinds, boxes and `_page_arcs` as today. Without
    `year`, bit-equal to today.
- Refactor `_page_decision` into evidence and decision so both paths share one code path.

- [ ] **Step 1: Write the failing tests**

```python
def test_decide_corners_without_year_is_unchanged(...):   # bit-equal on the existing corner fixtures
def test_three_square_pages_outvote_one_pages_rounded_points(...):
    # 4 synthetic pages, 3 with square printed corners, 1 whose network border is rounded but whose printed corners
    # are square: with year_corners over the 4, the fourth page's corners are square
def test_year_radius_is_a_share_of_each_page(...):        # Review Focus 3: pages 4000 and 6000 px long, one u:
                                                          # radii in px scale with L
```

- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_corners.py -q`. Expected: new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command. Expected: all pass.
- [ ] **Step 5: Commit** `frame: one corner style and radius per year`.

---

### Task 5: The decision in passes (`shape.py`)

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/shape.py`
- Test: `pipeline/tests/test_frame_shape.py`

**Interfaces:**
- Consumes: Tasks 2-4.
- Produces:
  - `sides_pass(p_net, lum, model, labels=None) -> SidesRecord | None`: steps 1-2 and `snap.candidates_of`; the
    record carries `fit`, `lines`, `cands`, `shape` and `year.sheet_sides(...)` (None for a page with no map region).
  - `corners_pass(record, p_net, lum, model, sheet_year: year.SheetYear) -> corners.PageCorners`: the frame from
    `snap.snap_frame(..., chosen=sheet_year.sides)` (its own choice when `sides` is None), then
    `corners.corner_evidence` on it.
  - `decide(p_net, p_learned, lum, model, params, bounds, maps=1, labels=None, timing=None, record=None,
    sheet_year=None, year_corners=None)`: with all three given, the sides from `sheet_year` and the corners from
    `year_corners` (sharing sheets) or alone (exceptions); with none given, today's per-page decision (with Task 2's
    mixture). `Cut` gains `shares: float | None` and `year: dict | None` (w, h, w_sd, h_sd, p_round).
- Carry `fit` and `lines` in the record (no recompute of steps 1-2); recompute nothing else that a pass already has.

- [ ] **Step 1: Write the failing tests**

```python
def test_decide_in_passes_with_a_one_sheet_year_equals_decide_alone(synthetic_page):
    # sides_pass -> infer_year([that sheet]) -> corners_pass -> year_corners([it]) -> decide(...): same deletion
    # as decide(...) with no year
def test_decide_takes_the_years_sides(synthetic_page):   # a SheetYear choosing each side's runner-up: the cut sits there
```

- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_shape.py -q`. Expected: new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `cd pipeline && uv run pytest tests/test_frame_shape.py tests/test_frame_snap.py
  tests/test_frame_corners.py tests/test_frame_year.py -q`. Expected: all pass.
- [ ] **Step 5: Commit** `frame: the page decision in passes for the year`.

---

### Task 6: Stage `frame` and the scores run the year (`run.py`)

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/run.py`, `pipeline/README.md` (only lines describing the frame decision),
  `pipeline/dvc.yaml` (regenerated if the stage's dependencies change: `cd pipeline && uv run sfzmaps build
  --write-dvc-yaml`)
- Test: `pipeline/tests/test_frame_run.py`

**Interfaces:**
- Consumes: Task 5.
- Produces:
  - `predict_series`: pool pass `sides_pass` per page (several-map pages and no-region pages skip the year), then in
    the parent `year.infer_year` over the series' records sorted by sheet id, then pool pass `corners_pass`, then in
    the parent `corners.year_corners` over the sharing sheets, then pool pass `predict_page` with the record and the
    year. Records travel to workers as the pool's arguments.
  - `outline.json` `"shape"` gains `"shares"` and `"year"`; `fits.json` likewise via `fit_json`.
  - `score_dev`: each held-out sheet's year is inferred from its series' pages with every sheet of its fold left out
    (the held-out sheet itself in), the other pages on the final model's chances; `score_test`: from the series'
    pages with the test sheet in, as a new page.
  - `predict_all` the same per series.

- [ ] **Step 1: Write the failing tests**

```python
def test_series_pages_share_the_year(stub_pages):          # 4 stub pages of one series: each outline has the same year
def test_several_map_pages_stay_out_of_the_year(...):     # Review Focus 4, incl. a series with every page left out
def test_pool_order_does_not_change_the_result(...):      # Review Focus 5: records shuffled -> identical outputs
def test_dev_scoring_leaves_the_fold_out_of_the_year(...): # spy on year.infer_year: no sheet of the scored fold but itself
```

- [ ] **Step 2: Run** `cd pipeline && uv run pytest tests/test_frame_run.py -q`. Expected: new tests FAIL.
- [ ] **Step 3: Implement**; update the README lines; regenerate `dvc.yaml` if its output changes.
- [ ] **Step 4: Run** `cd pipeline && uv run pytest tests/test_frame_run.py tests/test_frame_look.py
  tests/test_build.py -q`. Expected: all pass.
- [ ] **Step 5: Commit** `frame: stage frame infers each year's frame`.

---

### Task 7: Every page again, read-only, for the owner's eye

No package change. Script and outputs in `S2=/private/tmp/claude-501/-Users-sbuss-workspace-sfzoning/119f097a-c817-425e-9eac-b7ec3d41ca9b/scratchpad/frame-year-all/`.
Inputs exactly as Task 8 of the previous plan: import the harness
`/private/tmp/claude-501/-Users-sbuss-workspace-sfzoning/119f097a-c817-425e-9eac-b7ec3d41ca9b/scratchpad/frame-border-all/run_all.py`
(read-only) for `_jobs` and its saved `border_model*.json`, refit only the new fields from Task 1 (training pages use
their fold's model), and run the year per series in the passes of Task 6 (training sheets: their year without their
fold's other sheets). CPU, 4 processes.

- [ ] **Step 1: Decide every map page** (369), writing per page the deletion `.png` and a `.json` as Task 8 did, plus
  `shares` and the year.
- [ ] **Step 2: Contact sheets** of every series, as Task 8's (`run_all._tile`), today's cut cyan, the new cut
  magenta, title "RESULT, not a training image: <series> (k of n). Cyan: today's cut. Magenta: new cut (one frame per
  year)." Plus one sheet of the 20 pages of the debug list (same pages and order as
  `.../scratchpad/frame-border-all/broken.py`), captioned with each page's old complaint, and a list of every page
  whose year step called it an exception.
- [ ] **Step 3: Report**: each series' year (w, h, sds, p_round), the exceptions, seconds per page (median, max)
  beside Task 8's (median 12.5 s, max 50.7 s), and for the 20 debug pages which side or corner changed.
- [ ] **Step 4: Stop.** The coordinator shows the owner the sheets and waits for his look. Building stages (`frame
  --dev`, `build --force frame-model`, `build frame`) waits for his word.
