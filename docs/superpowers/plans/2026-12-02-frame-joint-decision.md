# The frame as one joint decision: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The frame cut of every page (four sides, notches, corner arcs, removed boxes) chosen in one exact decision
by probability, from measured likelihood ratios with learned weights, replacing the staged outline search that cut
1964 sheet 4 at 50%.

**Architecture:** The straight pieces `rules.rule_labels` finds are joined into lines (`lines.py`). Every possible
side, notch, arc and box is a candidate part built on those lines (`parts.py`); each measured quantity of a part is
turned into a log likelihood ratio by families fitted on the training frames (`families.py`); the most probable cut
and the normaliser `Z` are computed exactly by enumerating top-bottom pairs and summing or maximising left and right
independently (`joint.py`, one algorithm under three semirings); the weights and the labelled cut are fitted in
`fit.py`. `shape.decide` and `run.py` call these, so stages `frame-model` and `frame` use them.

**Tech Stack:** Python 3, numpy, scipy, torch (CPU float64, for exact sums with gradients), opencv, pytest; the
existing `sfzmaps.frame` package and its DINOv2 layout heads (unchanged in form).

**Spec:** `docs/superpowers/specs/2026-12-02-frame-joint-decision-design.md` (binding; read it fully before any
task). Measurements behind it: `frame-facts.md` and `debug-frame-1964-p05.md` in
`/Users/sbuss/workspace/sfzoning/.claude/worktrees/placement-one-process/.superpowers/handoff/frame-joint-decision/`
(local, not in git; the numbers the tests use are restated in "Measured values" below).

## Global Constraints

Every task's requirements include these. They are the owner's standing rules (spec, "Owner decisions" and
"Anti-goals"):

- No thresholds, penalties, windows, bounds, limits or "widened by" factors typed by hand anywhere in the decision of
  the cut. Anything numeric is learned or measured from the training frames. Computational settings (grid steps,
  float precision) only where they cannot change the answer, and named as such in a comment.
- One method for every map: no code path or number that depends on series or year.
- Probabilities with measured spreads; mixtures where there are kinds (count chosen by held-out likelihood, never
  typed). Correlated evidence is never multiplied as if independent: one learned weight per kind discounts it.
- The 24 test frames (`pipeline/inputs/frame-labels-test/`) never fit a number, choose a variant, or decide
  anything. They are only scored and reported.
- A side is a printed line or the page's own edge; blank paper never moves a side, notch edge or box edge.
- No step fixes a side, the turn, a notch or a box before the others are weighed. A candidate may be dropped only by
  the exact float bound of spec section 5 (its upper bound on what it adds to `Z` below `2^-52` of `Z`).
- Exact maximum and exact `Z`: no approximate fallback. If they cannot be had, stop and report.
- Deterministic and near instant per page.
- `$0`: every command that can spend runs with `SFZMAPS_MAX_USD=0`. Nothing here calls a paid API.
- No push, no pull request, no merge. Commit on branch `worktree-frame-finder-fix` only. Never commit
  `pipeline/data/`. Never use `git stash`. Never run an `edition-*` or `period-*` stage.
- `rules.py` stays byte-identical (its `RUN`, `ACROSS`, angle family are a non-goal, issue 72). It reads
  `shape.ANGLE_MAX` for its trial angles; that constant stays in `shape.py` with the comment "read only by
  `rules._angles` (non-goal, issue 72)" and nothing else may read it.
- Tests: targeted only, `cd pipeline && uv run pytest tests/<file> -q`. No trivial assertions, no tests of numpy,
  scipy, torch or opencv. Do not run the whole pipeline suite per task. No `sfzmaps` command, build, or write under
  `pipeline/data` before Task 12, except where a task says otherwise.
- Commit messages end with the two lines:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_01UjTgrjaAFkrJzzkBAuCpH3`.
- One module per responsibility in `pipeline/src/sfzmaps/frame/`; follow the package's docstring style (a module
  docstring that says what it decides and from what).

## Measured values the tests draw from

Synthetic tests use these figures (from `frame-facts.md`, cited by section in each test's comment). Lengths in px are
for a 6,600 px page side; tests on smaller pages scale them by the page's long side / 6,600.

| figure | value | frame-facts |
|---|---|---|
| reading of frame-side rules, p5/p25/p50/p75/p95 | .21 / .54 / .76 / .89 / .97 | §4d |
| reading of inside-map rules, p5/p25/p50/p75/p95 | .000 / .000 / .0001 / .001 / .023 | §4d |
| long rules (>= 1,000 px) really frame, by reading bin | <.05: 78 rules 0.008; .05-.10: 3 rules 0.78; .10-.20: 6 rules 0.998; .20-.30: 13 rules 0.999 | §2.3 |
| ink curve on ink on no rule | sigmoid(0.629 + 1.117 logit(q)) | §2.3 |
| coverage of a labelled side by its rules | p5 0.961, p50 0.993 | §4e |
| side angle about the frame angle | robust sd 0.147 deg, p95 0.37 | §4b |
| adjacent sides (horizontal - vertical) | robust sd 0.162 deg | §4b |
| bow, inward-signed | robust sd 2.8 px, p95 6.5 px | §4b |
| labelled edge scatter about its fit | p50 1.1 px, p95 3.1 px | §4b |
| thickness of frame-side rules, p50/p95 | 7.1 / 24.7 px | §4d |
| thickness of inside-map rules, p50/p95 | 2.2 / 7.1 px | §4d |
| distance of frame side to page edge, p50 | 0.062 of the page | §4d |
| corner arc radius (1921/1929/1935), p5/p50/p95 | 115 / 236 / 256 px | §4b |
| corner inset notches | 721 x 770, 773 x 721 px; side notch 996 x 1,237 px | §4b |
| training pages by framed sides | four framed 40 (+2 corner-inset pages); none 4 (1948 photos); "one 3", "two 2" as §4a words them; 29 of 196 sides are page edges | §4a |
| the 1964 sheet 4 line | reading 0.225, 0.414 of the frame span, 0.090 of the page from the edge, ends 2,300 and 790 px short of the other sides, thickness 10.6 px | §4f |
| 1948/6a map line edge to edge | reading 0.220 | §2.3 |

## Review Focus

Inputs the spec implies but no case in "How it is checked" exercises, most likely to bite first. Each has its test in
the task named.

1. **A side with no straight line found** (test 1929 p14 left: a broken stroke at the scan edge, no piece). Expected:
   that side is the page edge and the other three stay on their rules. Test in Task 9
   (`test_a_side_with_no_line_takes_the_page_edge`).
2. **A family with no lines at all, or a page of solid ink.** Expected: the cut is the page's four edges (less any
   box), no error, probability 1 for a page with no line of either family. Test in Task 6
   (`test_no_lines_gives_the_page_edges_with_certainty`) and Task 9 (`test_all_ink_page_does_not_crash`).
3. **Two vertical lines that cross inside a box place** (the sorting by crossing position breaks). Expected: max and
   `Z` still equal brute force. Test in Task 6 (`test_lines_crossing_inside_a_box_match_brute_force`).
4. **Determinism and ties.** Expected: the same page gives byte-identical outputs on two runs and in one or four
   worker processes; exact ties in the maximum go to a fixed order (lower line index, page edge first). Test in
   Task 6 (`test_ties_go_to_the_fixed_order`) and Task 10 (`test_score_pool_matches_one_process`, kept).
5. **A page listed with several maps** keeps the per-pixel decision, now on the line-calibrated chances. Expected:
   `decide.decide` runs, no cut and no probability are recorded, outline `"shape": null`. Test in Task 9
   (`test_multi_map_page_keeps_the_per_pixel_decision`, rewritten).

## Coordinator's decisions on points the plan draft left open

- **Joining:** "one fit vs two fits" always favours two fits, so joining uses the measured residual distributions of
  same-rule and other piece pairs (Task 2 as written). This is the spec's measured-odds intent.
- **Boxes overlapping notches or arcs:** Task 1 counts, on the training pages, the box places that overlap any notch
  or arc candidate region. In the decision such a box and notch (or arc) are mutually exclusive alternatives, handled
  exactly by enumerating the overlapping pairs inside `joint.py` (Task 6 adds a brute-force test with one such pair).
- **Leave-one-sheet-out honesty:** the line calibration (Task 3) and the ink curve are refitted per held-out sheet in
  the leave-one-sheet-out report (Task 7); only the shipped model uses all training pages.
- **Data for Tasks 1 and 11:** where this worktree's `pipeline/data/frame/` lacks a page's features or dev logits,
  read them (read-only) from `/Users/sbuss/workspace/sfzoning/.claude/worktrees/placement-one-process/pipeline/data/frame/`.
  Never write there.

---

## File structure

New modules in `pipeline/src/sfzmaps/frame/`:

| file | responsibility |
|---|---|
| `lines.py` | pieces -> lines: each piece's weighted quadratic fit (moment sums), the measured join model, the join, each line's reading |
| `parts.py` | candidate parts of a cut on a page's lines: the `Cut` type, region tables of a field (inclusion-exclusion corner tables), each part's measured raw values, box places, drawing a cut to masks |
| `families.py` | per kind, the fitted likelihood families (labelled vs rejected) and the log likelihood ratio of a value |
| `joint.py` | the exact decision: maximum, `Z`, side marginals, and the labelled-cut sum, as one algorithm under three semirings; the float-bound skip |
| `fit.py` | per training page its facts, the labelled cut, the families, the weights, the leave-one-sheet-out report and kind ablation; the `JointModel` stored in `model.json` |

Changed: `learned.py` (line calibration replaces the long-line curve), `paper.py` (the slide on a `Cut`, shift only,
no `TILT_MAX`, no `NOTCH_MIN_PX`, no reach), `shape.py` (`decide` calls the above; the staged search deleted),
`blocks.py` (only `_ellipse_on`, `_ellipse_gain`, `label_kind` and their helpers stay), `geometry.py` (only
`cost_field` and helpers the new modules use stay), `run.py` (fit and pages wired; `PARAMS`, block bounds and side-ink
ranking gone), `look.py` (the comparison contact sheet), `pipeline/dvc.yaml` (regenerated), `pipeline/README.md`
(frame sections). Deleted: `notches.py`, `tests/test_frame_notches.py`. `rules.py` untouched.

---

### Task 1: Feasibility measurement (before any building)

The spec (section 5) requires measuring `n_h`, `n_v`, `B` and the time per page on every training page before
building, and stopping if exact and near instant cannot both be had. This task writes no code in the repo.

**Files:**
- Create (scratch, not committed): `<scratchpad>/feasibility/measure.py`
- Create (committed): `docs/superpowers/plans/2026-12-02-frame-joint-decision-feasibility.md`

**Interfaces:**
- Consumes: `rules.rule_labels`, `data.labelled_sheets`, `data.load_label`, `data.load_luminance`,
  `run.load_dev_logits`, `run.chances`, this worktree's `pipeline/data/frame/model/` (51-sheet model; read-only) and
  `pipeline/data/work/` pages.
- Produces: the report; the measured join statistics (one-line RMS residual of same-side piece pairs vs other pairs,
  their prior share) that Task 2 then implements properly.

- [ ] **Step 1: Write the measurement script in the scratchpad.** Run it with
  `cd pipeline && uv run python -I <scratchpad>/feasibility/measure.py` (add `sys.path.insert(0, "<worktree>/pipeline/src")`
  at its top, since `-I` ignores `PYTHONPATH`). Nothing under `pipeline/` is written. Per training page (all 54
  labelled training pages for lines; the 51 with dev logits for `B`):
  1. pieces from `rules.rule_labels(lum)`; family "h" when a piece's bounding box is at least as wide as tall,
     else "v"; per piece the ink-weighted quadratic fit across = c0 + c1 s + c2 s^2 (s = x for "h", y for "v");
  2. the pieces along each labelled side, by the definition Task 2 uses (`lines.side_pieces`, see there); the
     one-line RMS residual of every pair of pieces of one family on the page, labelled "same" when both are along
     one labelled side;
  3. a prototype join: agglomerative, best pair first, joining while the posterior of "one line" from log-normal
     fits of the same/other RMS distributions and their prior share exceeds one half;
  4. `n_h`, `n_v` unjoined (an upper bound) and joined;
  5. `B`: 8-connected places of ink-weighted px where the dev chances' "block" beats both "map" and "outside";
  6. corner-notch candidate count per corner: (h-line, v-line) pairs both lying inside the page quadrant of that
     corner; mid-side notch candidates per side: (inner line, two end lines) triples;
  7. timing, on the 3 pages with the largest `n_h^2 x n_v`: the corner tables `Q[corner][i, j]` of a stand-in field
     (the ink) by the method Task 4 uses (per-row interval sums from row prefix sums), and the exact top-bottom
     enumeration in torch float64 (logsumexp and max, both), with `(B+1)^2` box cells per pair; plus today's
     `shape.decide` seconds on the same pages (the replay's call, from the dev chances), for comparison.
- [ ] **Step 2: Run it** and check it printed one row per page and the three timings.
- [ ] **Step 3: Write the report** (`...-feasibility.md`, under 80 lines): a table per page (`n_h`, `n_v` unjoined
  and joined, `B`, notch candidate counts), max and median, the timings beside today's decision on the same pages,
  the measured join statistics, and the verdict. Describe the method; cite no scratch path.
- [ ] **Step 4: Commit the report only.**

```bash
git add docs/superpowers/plans/2026-12-02-frame-joint-decision-feasibility.md
git commit -m "frame: feasibility of the exact joint decision, measured on the training pages"
```

- [ ] **Step 5: Gate.** The coordinator reads the report. If the exact enumeration (with the notch and box work) is
  slower than today's `shape.decide` on any of the timed pages, or exactness needs any approximation, the
  coordinator **stops and reports to the owner** with the report, before Task 2. Otherwise continue.

---

### Task 2: `lines.py`: pieces joined into lines

**Files:**
- Create: `pipeline/src/sfzmaps/frame/lines.py`
- Test: `pipeline/tests/test_frame_lines.py`

**Interfaces:**
- Consumes: `rules.rule_labels(lum) -> (labels, n)`; `data.load_label` polygons.
- Produces:
  ```python
  @dataclass(frozen=True)
  class Line:
      family: str                          # "h" (top/bottom family) or "v" (left/right family)
      coef: tuple[float, float, float]     # across = c0 + c1*s + c2*s**2; s = x for "h", y for "v" (page px, px centres)
      extent: tuple[float, float]          # (lo, hi): min and max residual of its ink across its fit, px
      stretches: tuple[tuple[float, float], ...]   # covered along-intervals [s0, s1), merged, sorted
      pieces: tuple[int, ...]              # rule label numbers
      ink: float
  @dataclass(frozen=True)
  class JoinModel:
      same: tuple[float, float]            # log-normal (mu, sigma) of the one-line RMS residual (px) of pieces along one labelled side
      other: tuple[float, float]           # the same for every other pair of pieces of one family on those pages
      prior: float                         # share of "same" pairs among all pairs counted
      def to_json(self) -> dict: ...
      @classmethod
      def from_json(cls, d: dict) -> "JoinModel": ...
  @dataclass
  class PieceMoments:   # per piece (rule label 1..n): family, ink-weighted moment sums for the quadratic fit, along range, ink
      family: np.ndarray; sums: np.ndarray; along: np.ndarray; ink: np.ndarray
  def piece_moments(lum, labels) -> PieceMoments
  def side_pieces(moments: PieceMoments, polygons, shape) -> dict[str, list[int]]   # per labelled side, its pieces
  def pair_rms(moments: PieceMoments, i: int, j: int) -> float
  def measure_join(pages: Sequence[tuple[PieceMoments, dict[str, list[int]]]]) -> JoinModel
  def find_lines(lum, labels, join: JoinModel) -> tuple[list[Line], list[Line], np.ndarray]   # (h lines, v lines, line_of: rule label -> line id, h first then v; 0 = none)
  def readings(line_of: np.ndarray, labels: np.ndarray, p: np.ndarray, lum) -> np.ndarray       # per line, ink-weighted mean of p1 + p2
  ```

Definitions to implement (spec section 1):
- A quadratic fit of a union of pieces comes from summed moments (sum of w, w s^k for k = 0..4, w s^k y for
  k = 0..2, w y^2, with w the px ink), so any pair's one-line residual is O(1) from the two pieces' sums.
- A piece is **along a labelled side** when all its ink lies outside the label polygon, its family matches the side,
  the side is the polygon's nearest edge to it, and no other piece of that family lying outside the polygon is
  nearer that edge over any part of its along-range (the innermost rule; label rule 1). Sides are the polygon's
  edges classed by direction (family) and by which side of the polygon's centroid they lie.
- Join: agglomerative, the pair with the highest posterior log odds first, refitting the merged group's moments,
  while the posterior of "one line" exceeds one half (even odds, as `decide.py`). The odds come from the two
  log-normals and the prior share, all measured by `measure_join`. The gap between pieces does not enter.
- Ties in the join order go to the lower piece numbers (determinism).

- [ ] **Step 1: Write the failing tests**

```python
def test_moments_give_the_same_fit_as_least_squares():
    # a 3-piece synthetic stroke: the moment fit of the union equals np.polyfit on the union's px, weighted by ink
    ...
    assert np.allclose(fit_from_moments, np.polyfit(s, y, 2, w=np.sqrt(ink)), atol=1e-6)

def test_pieces_of_one_ruled_side_broken_by_crossings_become_one_line():
    # a frame rule (thickness 7 px, frame-facts §4d p50) broken in 8 places by crossing verticals (1935 p07 bottom:
    # 8 pieces, §4e), scatter 1.1 px about the fit (§4b p50); join model: same/other measured on a two-page set
    h, v, line_of = lines.find_lines(lum, labels, join)
    assert len({line_of[k] for k in rule_ids_of_the_bottom_rule}) == 1

def test_two_parallel_rules_15_px_apart_stay_two_lines():
    # thin rule + bar, gap to nearest parallel p50 15 px (§4d)
    assert line_of[thin_id] != line_of[bar_id]

def test_measure_join_counts_same_pairs_only_along_one_labelled_side():
    jm = lines.measure_join(pages)
    assert 0 < jm.prior < 1 and jm.same[0] < jm.other[0]

def test_side_pieces_take_the_innermost_rule_only():
    sp = lines.side_pieces(m, [polygon], lum.shape)
    assert thin_id in sp["top"] and bar_id not in sp["top"]

def test_reading_is_the_ink_weighted_mean_over_the_lines_px():
    r = lines.readings(line_of, labels, p, lum)
    assert r[k] == pytest.approx(expected_weighted_mean)

def test_join_model_round_trips_through_json(): ...
```

- [ ] **Step 2: Run and see them fail:** `cd pipeline && uv run pytest tests/test_frame_lines.py -q` (ImportError).
- [ ] **Step 3: Implement `lines.py`** with the signatures above.
- [ ] **Step 4: Run:** `cd pipeline && uv run pytest tests/test_frame_lines.py -q` - all pass.
- [ ] **Step 5: Commit** `lines.py` and its test: `frame: join printed pieces into lines by measured odds`.

---

### Task 3: `learned.py`: the line calibration replaces the long-line curve

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/learned.py` (whole module: `Chances.rule` becomes `Chances.line`; `rule_rows`
  becomes `line_rows`; `apply` takes lines)
- Test: `pipeline/tests/test_frame_learned.py` (rewrite the rule tests)

**Interfaces:**
- Consumes: `lines.readings`, `line_of` from Task 2.
- Produces:
  ```python
  @dataclass(frozen=True)
  class Chances:
      line: tuple[float, float]    # intercept, coefficient of logit(reading): the chance a whole line is outside the labelled cut
      ink: tuple[float, float]     # unchanged
  def line_rows(p, lum, cls, labels, line_of) -> np.ndarray     # (n, 3): ink, reading, share of its ink the label calls outside or box
  def ink_rows(p, lum, cls, labels) -> np.ndarray                # unchanged
  def fit(line_rows, ink_rows) -> Chances
  def apply(p, lum, chances, labels, line_of) -> np.ndarray      # (3, h, w) float32, as today but per line
  ```
  The length term goes (spec section 3.1). `ink_rows` and the ink curve are unchanged. `model.json["chances"]` holds
  `{"line": [a, b], "ink": [i0, i1], "fitted_on": {...}}`; a model whose chances have `"rule"` is stale (Task 10).

- [ ] **Step 1: Write the failing tests**

```python
def test_line_curve_has_no_length_term():
    # two lines with the same reading, 300 px and 3,000 px long, get the same chance
    q = learned.apply(p, lum, Chances(line=(-2.0, 1.5), ink=(0.629, 1.117)), labels, line_of)
    assert q[1][short_px].mean() + q[2][short_px].mean() == pytest.approx(q[1][long_px].mean() + q[2][long_px].mean())

def test_fit_recovers_a_known_line_curve():
    # rows drawn from sigmoid(-3 + 1.8 logit(r)), readings spread like frame-facts §4d (both classes)
    got = learned.fit(rows, ink_rows)
    assert got.line == pytest.approx((-3.0, 1.8), abs=0.15)

def test_the_1964_line_is_not_made_frame_by_its_length():
    # the curve fitted on frame-facts §2.3's four long-rule bins (78 @ .008, 3 @ .78, 6 @ .998, 13 @ .999),
    # applied to the 1964 line (reading 0.225, §4f): one chance per line, equal to the curve at 0.225
    assert q_line == pytest.approx(sigmoid(a + b * logit(0.225)))
```
  Keep `test_apply_keeps_the_models_split_between_outside_and_box`, `test_apply_leaves_other_ink_to_the_ink_curve`,
  `test_apply_does_not_modify_its_input`, `test_chances_round_trip_through_json` adapted to the new signature.
- [ ] **Step 2: Run:** `cd pipeline && uv run pytest tests/test_frame_learned.py -q` - the new ones fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command - all pass.
- [ ] **Step 5: Commit:** `frame: calibrate a line's chance from its reading alone (the length term goes)`.

---

### Task 4: `parts.py`: candidate parts, region tables, drawing

**Files:**
- Create: `pipeline/src/sfzmaps/frame/parts.py`
- Test: `pipeline/tests/test_frame_parts.py`

**Interfaces:**
- Consumes: `lines.Line`, line readings; `blocks._ellipse_on`; a field `F` (float32, page shape).
- Produces:
  ```python
  EDGE = -1                                    # a side index meaning "the page's own edge"
  CORNER_SIDES = (("top","left"), ("top","right"), ("bottom","left"), ("bottom","right"))
  @dataclass(frozen=True)
  class CornerNotch: corner: tuple[str, str]; h: int; v: int          # inner edges: an h-line and a v-line
  @dataclass(frozen=True)
  class SideNotch: side: str; inner: int; ends: tuple[int, int]       # inner edge of the side's family, two end lines of the other
  @dataclass(frozen=True)
  class Box: place: int; kind: str; lines: tuple[int, int, int, int] | None; ellipse: tuple[float, float, float, float, float] | None
  @dataclass(frozen=True)
  class Cut:
      top: int; bottom: int; left: int; right: int                     # line index in its family, or EDGE
      arcs: tuple[int, int, int, int]                                    # radius px per corner (CORNER_SIDES order)
      corner_notches: tuple[CornerNotch, ...]; side_notches: tuple[SideNotch, ...]; boxes: tuple[Box, ...]
  @dataclass
  class PageParts:      # everything the decision needs about one page, field-independent
      h: list[Line]; v: list[Line]; reading_h: np.ndarray; reading_v: np.ndarray; shape: tuple[int, int]
      uncovered: dict[str, np.ndarray]   # per side role, (n_own, n_other): uncovered length of the line beyond its corner with each neighbour line (or EDGE as last column), px; spec 3.3's per-corner split
      gap: np.ndarray                    # (n_h + 1, n_v + 1): distance between the two lines' nearest ink ends at their meeting, px (EDGE row/col: where the line meets the page edge)
      angle: np.ndarray                  # (n_h, n_v): angle between the two lines at their meeting, degrees
      places: list[Place]                # box places, see Place
      corner_notches: list[CornerNotch]; side_notches: list[SideNotch]
  @dataclass(frozen=True)
  class Place: label: int; rect: tuple[int, int, int, int] | None; ellipse: tuple[float, float, float, float, float]   # (cx, cy, a, b, theta)
  @dataclass
  class Drawn:          # a cut realised on the page: each side's curve (coef, cutting offset) or None (page edge), arc radii, notch and box shapes; what paper slides and masks draws
      sides: dict[str, tuple[tuple[float, float, float], float] | None]; arcs: tuple[int, int, int, int]
      notches: list[dict]; boxes: list[dict]
  @dataclass
  class RegionTables:   # one field's sums
      total: float
      beyond: dict[str, np.ndarray]       # per side role, (n,): sum of F on the outer side of the line's cutting edge
      corner: dict[tuple[str, str], np.ndarray]   # (n_h + 1, n_v + 1): sum of F beyond both (EDGE: empty)
      arc: Callable[[tuple[str, str], int, int], np.ndarray]   # per corner and line pair, sum of F in the fillet for every radius 0..R (cumulative)
      place: np.ndarray                   # per box place and shape, sum of F in the shape
  def page_parts(h, v, reading_h, reading_v, block_places: np.ndarray, lum, D) -> PageParts   # the ellipse shapes are fitted on D (the decision's field); every field is then summed over the same shapes
  def region_tables(pp: PageParts, F: np.ndarray) -> RegionTables
  def kept_sum(cut: Cut, pp: PageParts, rt: RegionTables) -> float     # sum of F over the cut's kept px, by inclusion-exclusion
  def draw(cut: Cut, pp: PageParts) -> Drawn                           # the cut as curves and shapes on the page
  def masks(drawn: Drawn, shape) -> tuple[np.ndarray, np.ndarray]     # (kept, removed) by the px-centre rule
  def block_places(p: np.ndarray, lum) -> tuple[np.ndarray, int]       # 8-connected ink-weighted px where p2 > p0 and p2 > p1; no minimum size
  ```

Definitions (spec section 2, settled points of section 7):
- A side cuts at its line's inner ink edge: top at `coef + extent.hi`, bottom at `coef + extent.lo`, left at
  `coef + extent.hi`, right at `coef + extent.lo` (y grows down, x right). The rule's ink is outside the cut.
- Kept region inside four sides = total - beyond(top) - beyond(bottom) - beyond(left) - beyond(right)
  + corner(TL) + corner(TR) + corner(BL) + corner(BR): every term depends on one h-line and at most one v-line. A
  corner notch's region and a side notch's region are sums and differences of the same corner tables; an arc's
  region is the fillet, tangent to both sides, radius `r`; a box's region is its shape. Every candidate's region is
  computed from the same curves `masks` draws, so the score and the drawn cut agree px for px.
- Corner tables by per-row interval sums over row prefix sums (exact by px centres).
- Arc radii: every whole px from 0 to the shorter of the two lines' lengths from their meeting point to their far
  ends (a computational grid; depends on the pair only).
- Box place shapes: the rectangle on the nearest enclosing lines (above, below, left, right) whose stretches reach
  across the place, if all four exist; and `blocks._ellipse_on` started from the place's moments, searched over the
  whole page (no crop, no bounds). `BLOCK_MIN_PX`, `CROP_MARGIN`, `WIDEN`, block bounds are not used.
- Corner-notch candidates: every (h-line, v-line) pair inside the page quadrant of the corner; side-notch
  candidates: every (inner line, end line pair) at that side. Notches do not overlap; at most one notch per corner.

- [ ] **Step 1: Write the failing tests**

```python
def test_kept_sum_equals_the_drawn_masks_sum():
    # random field, 3 h-lines and 3 v-lines tilted 0.3 deg and bowed 2.8 px (frame-facts §4b sds), every Cut of
    # four sides (EDGE included) with one corner notch and one arc: inclusion-exclusion == sum over masks()
    for cut in cuts:
        kept, removed = parts.masks(parts.draw(cut, pp), shape)
        assert parts.kept_sum(cut, pp, rt) == pytest.approx(F[kept & ~removed].sum(dtype=np.float64), rel=1e-9)

def test_a_side_cuts_at_its_rules_inner_edge():
    # a 7-px top rule (§4d p50): no px of the rule is kept by a cut with that top
    assert not kept[rule_px].any() and kept[first_row_inside].all()

def test_uncovered_length_splits_per_corner():
    # a line covering 41% of the span between its neighbours (the 1964 line, §4f): the two corner parts add to
    # the span's uncovered length
    assert pp.uncovered["top"][i, l] + pp.uncovered["top"][i, r] == pytest.approx(span * (1 - 0.414), abs=1)

def test_block_places_have_no_minimum_size():
    # a 3-px speck where p2 beats p0 and p1 is a place; a speck where p2 beats p0 only is not
    assert n == 1

def test_box_rectangle_sits_on_the_enclosing_lines():
    # a ruled legend box: its rectangle option's edges are the four ruled lines
    assert pp.places[0].rect == (top_i, bottom_i, left_j, right_j)
```
- [ ] **Step 2: Run:** `cd pipeline && uv run pytest tests/test_frame_parts.py -q` - fail.
- [ ] **Step 3: Implement `parts.py`.**
- [ ] **Step 4: Run** - pass.
- [ ] **Step 5: Commit:** `frame: candidate parts of a cut on the page's lines, and their region sums`.

---

### Task 5: `families.py`: measured likelihood ratios

**Files:**
- Create: `pipeline/src/sfzmaps/frame/families.py`
- Test: `pipeline/tests/test_frame_families.py`

**Interfaces:**
- Produces:
  ```python
  KINDS = ("ink", "reading", "coverage", "meeting", "squareness", "counts")   # one learned weight each; "counts" holds counts and sizes
  @dataclass(frozen=True)
  class Gaussians: weights: tuple[float, ...]; means: tuple[float, ...]; sds: tuple[float, ...]   # a mixture; 1 component = a Gaussian
      def logpdf(self, x: np.ndarray) -> np.ndarray
  def fit_mixture(x: np.ndarray, groups: np.ndarray) -> Gaussians   # count chosen by held-out likelihood, leaving one group (page) out at a time; no count typed
  @dataclass(frozen=True)
  class Exponential: rate: float
  @dataclass(frozen=True)
  class LogNormal: mu: float; sigma: float
  @dataclass(frozen=True)
  class Families:
      reading: dict[str, tuple[Gaussians, Gaussians]]       # role ("side", "notch", "box") -> (labelled, rejected), on logit(reading)
      coverage: tuple[Exponential, Exponential]              # uncovered px: labelled, rejected
      meeting: tuple[Exponential, Exponential]               # gap px between nearest ink ends
      squareness: tuple[Gaussians, Gaussians]                # corner angle - 90 deg
      page_edges: tuple[float, ...]                          # P(0..4 page-edge sides), measured share per training page
      notch_rate: float; box_rate: float                     # Poisson means per page
      arc: tuple[float, LogNormal]                           # (P(radius 0), radius distribution otherwise)
      notch_size: LogNormal; box_size: LogNormal             # on width x depth, px^2
      def to_json(self) -> dict: ...
      @classmethod
      def from_json(cls, d) -> "Families": ...
  def log_lr(fam: Families, kind: str, role: str | None, x: np.ndarray) -> np.ndarray   # log p_labelled(x) - log p_rejected(x)
  ```
  Page-edge sides carry no reading, coverage or squareness term (spec 3.6). Readings are clipped like
  `learned.EPS` (numerical) before the logit.

- [ ] **Step 1: Write the failing tests**

```python
def test_reading_log_lr_separates_frame_from_map_lines():
    # draw 487 labelled and 7,815 rejected readings matching frame-facts §4d's percentiles; fit; the log LR at the
    # frame p50 (0.76) is positive and at the map p95 (0.023) negative; at the 1964 line's 0.225 it is the fitted value
    assert families.log_lr(f, "reading", "side", logit([0.76]))[0] > 0 > families.log_lr(f, "reading", "side", logit([0.023]))[0]

def test_mixture_count_is_chosen_by_held_out_likelihood():
    # arc radii: a mass of none plus ornaments around 236 px (§4b p50); a two-cluster sample gives 2 components,
    # a one-cluster sample 1
    assert len(families.fit_mixture(two, groups).weights) == 2
    assert len(families.fit_mixture(one, groups).weights) == 1

def test_exponential_log_lr_is_linear_in_length():
    # so the coverage term splits per corner (spec 3.3)
    d = families.log_lr(f, "coverage", None, np.array([0., 100., 200.]))
    assert d[1] - d[0] == pytest.approx(d[2] - d[1])

def test_families_round_trip_through_json(): ...
```
- [ ] **Step 2: Run:** `cd pipeline && uv run pytest tests/test_frame_families.py -q` - fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** - pass.
- [ ] **Step 5: Commit:** `frame: likelihood families measured from the labelled frames`.

---

### Task 6: `joint.py`: the exact decision and `Z`

**Files:**
- Create: `pipeline/src/sfzmaps/frame/joint.py`
- Test: `pipeline/tests/test_frame_joint.py`

**Interfaces:**
- Consumes: `parts.PageParts`, `parts.RegionTables`, `parts.Cut`, `families.Families`, `families.log_lr`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class Semiring: name: str        # MAX (max-plus, with arg), SUM (log-sum-exp), LABEL (lexicographic: least disagreement, then log-sum-exp of the score over the tied cuts)
  MAX: Semiring; SUM: Semiring; LABEL: Semiring
  @dataclass
  class PartScores:     # per candidate part, its weighted score (float64 torch, differentiable in w), and per kind its unweighted sum
      ...               # fields mirror PageParts: sides per role, corners per pair, arcs, notches, box options, page-edge count
  def part_scores(pp: PageParts, rt: RegionTables, fam: Families, w: torch.Tensor) -> PartScores
  def solve(pp: PageParts, sc: PartScores, semiring: Semiring, disagreement: RegionTables | None = None) -> Solved
  @dataclass
  class Solved:
      value: torch.Tensor                  # MAX: best score; SUM: log Z; LABEL: see below
      least: float | None                  # LABEL: the least disagreement (ink px)
      cut: parts.Cut | None                # MAX: the arg max
      sides: dict[str, np.ndarray] | None  # SUM: per side role, P(side = each line, last entry EDGE)
  def probability(pp, sc) -> tuple[parts.Cut, float, dict[str, float]]   # the best cut, its P, and P of each chosen side
  ```
  `LABEL` returns `value` = log of the sum of `exp(score)` over all cuts whose disagreement equals the least (exact
  ties, spec section 4); `least` = that disagreement. The disagreement is the kept sum of the field
  `E = ink x (1[label says outside or remove] - 1[label says map])` (its `RegionTables`), computed by the same
  inclusion-exclusion.

Algorithm (spec section 5), the same code for all three semirings:
- For each (top, bottom) pair, top above bottom (`EDGE` included), the left choices and right choices are reduced
  independently: each side's factor holds its own terms (reading, coverage per corner, meeting, squareness with top
  and with bottom, its corner tables with top and with bottom), its two corners' arc sums and corner-notch sums,
  and its mid-side notches (a pass along the side over its end lines sorted by position, no two overlapping).
- Removed boxes and top/bottom mid-side notches couple left and right only by "lies between them": sort the
  v-lines by where they cross each box (or notch end), so the left-right plane falls into at most `(B+1)^2` cells
  of constant factor; each cell is a product of prefix reductions. Lines that cross inside a box are enumerated
  exactly.
- Left of right is required; top above bottom is required (as the region's crossing, not by a typed margin).
- A box place's factor is `1 (+) each shape's exp(score)` when wholly inside the four sides, else `1`.
- The count term of page-edge sides is scored once per page from how many of the four are `EDGE`: carried as a
  small state (0..4) through the top-bottom pair and the left/right reductions.
- Skip: a candidate part may be skipped only when its upper bound on what it adds is below `2^-52` of the running
  `Z` (SUM, LABEL) or cannot reach the running maximum (MAX). Name the constant `FLOAT_BOUND = 2.0 ** -52` with the
  comment "computational: float64 precision; cannot change the answer".
- Ties in MAX go to the fixed order: lower line index first, `EDGE` before any line, fewer parts before more.
- CPU float64 torch throughout (exact sums; `w` gradients for Task 7 by autograd). `torch.set_num_threads` stays the
  caller's.

- [ ] **Step 1: Write the failing tests**

```python
def brute(pp, sc, dis=None):   # every cut enumerated in Python on a tiny page: (max, arg, logsumexp, least, tied logsumexp)

def test_max_and_log_z_equal_brute_force():
    # 4 h-lines, 4 v-lines, 1 box place, 1 corner-notch candidate, arcs up to 3 px: random weights from N(1, 0.3)
    s = joint.solve(pp, sc, joint.SUM); m = joint.solve(pp, sc, joint.MAX)
    assert float(s.value) == pytest.approx(bz, rel=1e-12) and float(m.value) == pytest.approx(bmax, rel=1e-12)
    assert m.cut == barg

def test_labelled_sum_equals_brute_force_over_tied_cuts():
    # an arc over blank paper (zero ink) gives several cuts of equal least disagreement: all are summed
    lab = joint.solve(pp, sc, joint.LABEL, disagreement=rt_E)
    assert lab.least == bleast and float(lab.value) == pytest.approx(btied, rel=1e-12)

def test_side_marginals_sum_to_one_and_match_brute_force():
    for side, pr in s.sides.items():
        assert pr.sum() == pytest.approx(1.0, abs=1e-12) and np.allclose(pr, bmarg[side], atol=1e-12)

def test_lines_crossing_inside_a_box_match_brute_force():   # Review Focus 3
    ...

def test_no_lines_gives_the_page_edges_with_certainty():    # Review Focus 2
    cut, p, sides = joint.probability(pp_empty, sc)
    assert (cut.top, cut.bottom, cut.left, cut.right) == (EDGE,) * 4 and p == pytest.approx(1.0)

def test_skipping_by_the_float_bound_does_not_change_the_answer():
    # a page with 200 map lines read like §4d's inside-map p50: solve with and without the skip, same max, same Z
    assert float(a.value) == float(b.value) and a.cut == b.cut

def test_ties_go_to_the_fixed_order():                      # Review Focus 4
    # two identical candidate tops: the lower index wins, twice in a row
    assert m1.cut == m2.cut and m1.cut.top == 0

def test_gradient_of_log_z_is_the_expected_scores():
    # autograd d log Z / d w_k equals the brute-force expectation of S_k
```
- [ ] **Step 2: Run:** `cd pipeline && uv run pytest tests/test_frame_joint.py -q` - fail.
- [ ] **Step 3: Implement `joint.py`.**
- [ ] **Step 4: Run** - pass. Also time `test_skipping...`'s page and note it in the commit message body.
- [ ] **Step 5: Commit:** `frame: the exact joint decision and its normaliser`.

---

### Task 7: `fit.py`: labelled cut, families, weights

**Files:**
- Create: `pipeline/src/sfzmaps/frame/fit.py`
- Test: `pipeline/tests/test_frame_fit.py`

**Interfaces:**
- Consumes: Tasks 2-6.
- Produces:
  ```python
  @dataclass
  class PageFacts:          # one training page, made on a worker; field-dependent sums already taken
      sid: SheetId; pp: parts.PageParts; rt: parts.RegionTables; rt_label: parts.RegionTables
      label_sizes: dict      # from the label polygons: arcs (r = sqrt(area / (1 - pi/4)), frame-facts §4b), notch and remove sizes (`blocks.label_kind`), counts
  @dataclass(frozen=True)
  class JointModel:
      join: lines.JoinModel; families: families.Families; weights: dict[str, float]
      held_out: dict[str, dict]      # "series/sheet" -> {"families": ..., "weights": ...} fitted without that sheet (dev scoring)
      kinds_removed: tuple[str, ...]; fitted_on: dict; no_candidate: list[str]   # pages whose labelled part has no candidate (e.g. 1948/8's 15 px strip)
      def to_json(self) -> dict: ...
      @classmethod
      def from_json(cls, d) -> "JointModel": ...
  def page_facts(sid, lum, p_dev_raw, chances: learned.Chances, join: lines.JoinModel, polygons, remove) -> PageFacts
  def labelled(f: PageFacts) -> tuple[float, parts.Cut]        # least disagreement and one labelled cut (for reporting only)
  def fit_families(facts: Sequence[PageFacts]) -> families.Families
  def fit_weights(facts: Sequence[PageFacts], fam: families.Families, kinds=families.KINDS) -> dict[str, float]
  def fit_joint(facts: Sequence[PageFacts], join: lines.JoinModel) -> tuple[JointModel, dict]   # the model and its leave-one-sheet-out report
  ```

Definitions (spec sections 3-4):
- Labelled parts: the parts every least-disagreement cut shares (a part in some tied cuts but not all is in neither
  set). Rejected: every other candidate of that kind on the page. A rejected side line's coverage and meetings are
  measured with the labelled cut's neighbours in place.
- Sizes and counts (arcs, notch and box sizes, notch and box counts) come from the label polygons; the page-edge
  count from the labelled cuts.
- Weights maximise the sum over training pages of `LABEL.value - SUM.value` (log of the labelled cuts' summed
  probability), by L-BFGS on autograd gradients, starting from all ones (each kind independent).
- Leave-one-sheet-out: families and weights refitted without each sheet; held-out log probability per sheet, and
  per side whether the chosen side is the labelled one, per notch and box found or not. The line and ink curves are
  fitted once on all training pages' dev chances, as today's `score_dev` does (say so in the report).
- A kind is removed only if leaving it out does not lower the summed held-out log probability.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_duplicated_kind_shares_its_weight():
    # correlated evidence: the reading kind entered twice (identical scores) gets two weights summing to the single
    # kind's fitted weight (within 1e-3), not twice it
    assert w2["reading"] + w2["reading_copy"] == pytest.approx(w1["reading"], abs=1e-3)

def test_weights_recover_the_kind_that_separates():
    # synthetic pages where only the reading separates sides from map lines (§4d spreads) and coverage is drawn the
    # same for both: the reading weight is positive and the coverage kind is removed by ablation
    model, report = fit.fit_joint(facts, join)
    assert model.weights["reading"] > 0 and "coverage" in model.kinds_removed

def test_the_labelled_cut_is_the_least_disagreement_and_ties_are_kept():
    least, cut = fit.labelled(f)
    assert least == pytest.approx(brute_least) and (cut.top, cut.bottom, cut.left, cut.right) == truth_sides

def test_a_labelled_part_with_no_candidate_lists_the_page():
    # a 15 px strip notch (1948/8, §4b) too narrow to have lines: the page is in `no_candidate`, not dropped
    assert "s/strip" in model.no_candidate and len(report["sheets"]) == len(facts)

def test_joint_model_round_trips_through_json(): ...
```
- [ ] **Step 2: Run:** `cd pipeline && uv run pytest tests/test_frame_fit.py -q` - fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** - pass.
- [ ] **Step 5: Commit:** `frame: fit the weights and families on the labelled frames, held out one sheet at a time`.

---

### Task 8: `paper.py`: the slide onto paper, on a `Cut`

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/paper.py` (rewrite against `parts.Drawn`)
- Test: `pipeline/tests/test_frame_paper.py` (rewrite)

**Interfaces:**
- Consumes: `parts.Drawn`, `parts.draw`, `geometry.cost_field`.
- Produces: `def on_paper(drawn: parts.Drawn, D: np.ndarray, ink: np.ndarray) -> parts.Drawn`.

Each side, notch edge and box edge moves only by a shift along its normal (its direction and bow are its line's:
no added tilt, no `TILT_MAX`), inward from its rule's inner ink edge over the rows up to the first row holding ink
on its span, to the shift minimising today's `J(t) = E(t) + COST_FRAME x (ink in the first kept row)`; ties stay at
the rule. No `reach`, no `NOTCH_MIN_PX`, no `ALONG_BINS` (a shift has one value). Page-edge sides do not move. Arcs
keep the chosen radius (chosen exactly with the sides).

- [ ] **Step 1: Write the failing tests**

```python
def test_a_side_moves_onto_paper_not_onto_map_ink():
    # a 7 px rule (§4d p50), 4 px of paper, then map ink: the side ends between the rule and the map, ink kept 100%
def test_paper_never_moves_a_side_outward_or_off_its_line_direction():
    # the slid side's coef differs from the line's only in c0
def test_a_page_edge_side_does_not_move(): ...
def test_a_notch_edge_never_crosses_its_opposite_edge(): ...
```
- [ ] **Step 2-4: Run** `cd pipeline && uv run pytest tests/test_frame_paper.py -q` (fail, implement, pass).
- [ ] **Step 5: Commit:** `frame: slide a chosen cut onto paper along its own lines`.

---

### Task 9: `shape.decide` on the joint decision, the nine synthetic cases, and the deletions

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/shape.py` (replace the module body), `blocks.py`, `geometry.py`
- Delete: `pipeline/src/sfzmaps/frame/notches.py`, `pipeline/tests/test_frame_notches.py`
- Create: `pipeline/tests/synthetic_joint.py`, `pipeline/tests/test_frame_cases.py`
- Modify: `pipeline/tests/test_frame_shape.py`, `pipeline/tests/test_frame_blocks.py`

**Interfaces:**
- Consumes: Tasks 2-8.
- Produces:
  ```python
  @dataclass(frozen=True)
  class Decided:
      decision: decide.Decision; p: np.ndarray     # p: the line- and ink-calibrated chances (written as outside_prob.npz)
      cut: parts.Cut | None; drawn: parts.Drawn | None
      probability: dict | None                     # {"cut": P(chosen cut), "sides": {side: P(that side's choice)}}
  def decide(raw: np.ndarray, lum: np.ndarray, model: fit.JointModel, chances: learned.Chances, maps: int = 1,
             labels: tuple[np.ndarray, int] | None = None) -> Decided
  ```
  Steps: `rules.rule_labels` (unless given) -> `lines.find_lines` -> `learned.apply` -> if `maps > 1`,
  `decide.decide` on those chances (no cut, no probability) -> `parts.page_parts`, `region_tables(cost_field)` ->
  `joint.probability` -> `parts.draw` -> `paper.on_paper` -> `parts.masks` -> `decide.Decision` (outside = not kept
  and not removed; removed = boxes; the kept region is one piece by construction, so `_one_region` goes; if a cut
  ever splits it, that is a bug the tests must catch, not a fallback).

Delete, and grep that none remains in `pipeline/src/sfzmaps/frame/` (except `ANGLE_MAX` as the Global Constraints
say): `BOW_MAX`, `TILT_MAX`, `ARC_MAX`, `REACH`, `NOTCH_SPAN_MAX`, `NOTCH_ANGLE`, `NOTCH_REACH`, `NOTCH_CAP`,
`NOTCH_MIN_PX`, `STRIP`, `WIDEN`, `BlockBounds`, `block_bounds`, `BLOCK_MIN_PX`, `CROP_MARGIN`, `FRAME_ANGLES`,
`Params`, `frame_search`, `_plain_search`, `_notch_aware_search`, `_refit`, `_settle_outward`, `fit_sides_arcs`,
`greedy_notches`, `accept`, `side_ink_left`, `ANGLE_STEP`, `NOTCH_ANGLE_STEP`, `GRID`, `REFIT_ANGLE`, `REFIT_PX`,
`END_MARGIN`, `ARC_MARGIN`, and `Frame`, `Lines`, `Canvas` if nothing else uses them.

`synthetic_joint.py`: `make_case(**kw) -> (lum, raw, truth)` drawing frame rules, map lines, boxes and lettering
with the model's raw readings set per line (the "Measured values" table), and `measured_model() -> (JointModel,
Chances)`: families built from the table's figures (reading Gaussians from the percentiles, coverage and meeting
exponentials from the coverage p5/p50, squareness from the 0.162 deg sd, arcs and sizes from §4b), weights all 1
(each kind taken as independent: these tests check the decision's mechanics, Task 7's tests check weight learning),
the line curve fitted on §2.3's four long-rule bins, the ink curve (0.629, 1.117). Each figure cited in a comment.

- [ ] **Step 1: Write the nine case tests, one per spec case, each its own test, in `test_frame_cases.py`**

```python
def test_1_a_frame_like_line_that_stops_short_is_not_a_side():
    # the 1964 case (§4f): an interior line read 0.225, 0.414 of the frame span, 0.090 of the page in, ends short
    # by 2,300 and 790 px (scaled); the true frame rules read 0.76 (§4d p50); an ocean band of coast and lettering
    d = shape.decide(raw, lum, model, chances)
    assert truth["sides"] == _sides(d.cut) and the_line not in _edges(d.cut)
    assert abs(d.decision.deleted.mean() - truth["deleted_share"]) < truth["one_rule_width_share"]

def test_2_one_true_side_reading_low_is_still_chosen():
    # one side read at the frame p5 (0.21), three at p50 (0.76)
    assert _sides(d.cut) == truth["sides"]

def test_3_a_page_with_no_frame_takes_four_page_edges():
    assert (d.cut.top, d.cut.bottom, d.cut.left, d.cut.right) == (EDGE,) * 4

def test_4_the_thin_rule_inside_a_thick_bar_is_the_side():
    # bar 24.7 px (§4d p95 thickness) outside, rule 7.1 px (p50) inside it, 15 px apart (gap p50)
    assert d.cut.top == truth["thin_rule"]

def test_5_a_side_stays_on_its_rule_across_a_blank_band():
    # blank band 0.09 of the page with a little map ink (coast) between the rule and the map
    assert d.cut.left == truth["rule"] and not d.decision.deleted[coast_px].any()

def test_6_a_map_line_edge_to_edge_on_a_frameless_page_is_not_a_side():
    # the 1948/6a case: reading 0.220 (§2.3), page edge to page edge
    assert (d.cut.top, d.cut.bottom, d.cut.left, d.cut.right) == (EDGE,) * 4

def test_7_a_ruled_box_in_a_corner_is_a_corner_notch_on_its_inner_lines():
    # 721 x 770 px scaled (1960/1, §4b)
    assert d.cut.corner_notches == (CornerNotch(("top", "right"), truth["inner_h"], truth["inner_v"]),)

def test_8_a_box_like_grid_of_street_lines_is_not_a_notch():
    # two parallel street lines near the margin crossed by two streets, read at the map p95 (0.023)
    assert d.cut.corner_notches == () and d.cut.side_notches == ()

def test_9_a_ruled_legend_is_removed_and_lettering_only_as_the_reading_supports():
    # legend box mid-map, ruled: removed as its rectangle; an unruled lettering cluster read "block" at 0.9: an
    # ellipse; the same cluster read "block" at the reliability table's 0.1-0.2 bin: not removed
    ...
```
  In `test_frame_shape.py` keep and adapt: `test_cost_field_sign`, `test_all_ink_page_does_not_crash`,
  `test_multi_map_page_keeps_the_per_pixel_decision` (Review Focus 5), `test_decision_is_one_region_with_only_block_holes`;
  add `test_a_side_with_no_line_takes_the_page_edge` (Review Focus 1: the left rule broken into 3-14 px fragments
  1-14 px from the scan edge, absent on 20% of rows, 1929 p14, §4e) and `test_decide_records_the_probability_of_the_cut_and_each_side`
  (0 < P <= 1; each side's P >= P(cut)). Delete the tests of deleted code (frame search, notch-aware start, fillets
  by the old fit, tilt bounds, block bounds).
- [ ] **Step 2: Run:** `cd pipeline && uv run pytest tests/test_frame_cases.py tests/test_frame_shape.py tests/test_frame_blocks.py -q` - fail.
- [ ] **Step 3: Implement `decide`; delete the listed names and `notches.py`.** Then
  `grep -rnE "BOW_MAX|TILT_MAX|ARC_MAX|REACH|NOTCH_|STRIP|WIDEN|BLOCK_MIN_PX|CROP_MARGIN|FRAME_ANGLES|Params|lam_notch|lam_block" pipeline/src/sfzmaps/frame`
  prints nothing.
- [ ] **Step 4: Run** the Step 2 command - pass.
- [ ] **Step 5: Commit:** `frame: decide the cut jointly; the staged search and its typed limits go`.

---

### Task 10: `run.py`: stages `frame-model` and `frame` use it

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/run.py`, `pipeline/src/sfzmaps/frame/look.py` (only what reads removed
  names), `pipeline/dvc.yaml` (regenerated), `pipeline/README.md` (frame sections)
- Test: `pipeline/tests/test_frame_run.py`, `pipeline/tests/test_build.py` (only if it names frame modules)

**Interfaces:**
- Consumes: `shape.decide`, `fit.page_facts`, `fit.fit_joint`, `fit.JointModel`, `lines.measure_join`,
  `learned.line_rows`.
- Produces:
  - `fit(device, out, turn)`: after the temperature, on the workers: (a) per training sheet `lines.piece_moments` and
    `lines.side_pieces` -> `lines.measure_join`; (b) per sheet line and ink rows on dev chances -> `learned.fit`;
    (c) per sheet `fit.page_facts` on dev chances -> `fit.fit_joint`. `model.json` gains `"join"`, `"chances"` (line
    form), `"joint"`, `"joint_report"`; loses `"bounds"`, `"params"`. A model whose heads are current but lacks
    `"joint"` or has rule-form chances gets (a)-(c) only, no GPU turn (as the chances-only path today).
  - `model_stale` reports a model without `"joint"` or with `"rule"` chances.
  - `PageJob` carries `joint: fit.JointModel` instead of `bounds`; `score_dev` uses each sheet's `held_out` entry.
  - `outline.json`: `"shape"` becomes the cut record (each side's line coefficients and extent or "page edge", arcs,
    notches, boxes, the turn = mean direction of the line sides) and gains `"probability"`; `fits.json` likewise.
  - `pages.json` rows: `"p_cut"`, `"p_sides"`; `rank_pages` orders least certain first (lowest `p_cut`; ties: as
    given). `side_ink_left` columns go.
  - `PARAMS`, `_bounds` go.
  - `pipeline/dvc.yaml` regenerated with `cd pipeline && uv run sfzmaps build --write-dvc-yaml` (writes only that
    file; the new modules join stage `frame`'s deps).

- [ ] **Step 1: Write / adapt the failing tests**

```python
def test_the_model_is_stale_until_it_has_the_joint_fit(fake_world):
    # a current model whose model.json lacks "joint" is stale; fit() adds it without retraining heads
    assert run.model_stale(out) is not None
    run.fit("cpu", out); assert spy_train_head.calls == 0 and "joint" in json.loads(...)

def test_pages_rank_least_certain_first():
    rows = run.rank_pages([{"series": "s", "sheet": str(i), "p_cut": p} for i, p in enumerate([0.9, 0.2, 0.6])])
    assert [r["sheet"] for r in rows] == ["1", "2", "0"]

def test_outline_records_the_cut_and_its_probability(fake_world): ...
def test_dev_sheets_are_cut_by_a_joint_model_fitted_without_them(fake_world, spy_fit_joint): ...
```
  Keep every other `test_frame_run.py` test, adapted (no `PARAMS`, no `BlockBounds`), notably
  `test_score_pool_matches_one_process` (Review Focus 4) and `test_no_test_sheet_reaches_training`.
- [ ] **Step 2: Run:** `cd pipeline && uv run pytest tests/test_frame_run.py -q` - fail.
- [ ] **Step 3: Implement; regenerate `dvc.yaml`; update the frame sections of `pipeline/README.md` and `run.py`'s
  module docstring** (what is fitted, what each page records, no typed prices).
- [ ] **Step 4: Run:** `cd pipeline && uv run pytest tests/test_frame_run.py tests/test_build.py -q` - pass.
- [ ] **Step 5: Commit:** `frame: the model fits the joint decision; pages record its probability`.

---

### Task 11: Real-page check on 1964 sheet 4 and the four long map lines (CPU, read-only)

**Files:**
- Create (scratch only): `<scratchpad>/realpage/check.py`
- Append (committed): a "Real-page check" section to
  `docs/superpowers/plans/2026-12-02-frame-joint-decision-feasibility.md`

Uses the placement-one-process worktree's data, read-only: `W = /Users/sbuss/workspace/sfzoning/.claude/worktrees/placement-one-process`.
Its model is the 51-sheet one, so the joint fit is made in the scratch script on W's 51 training sheets and W's dev
logits (W's own labels, `W/pipeline/inputs`), in memory, never written under `W/` or this worktree's `pipeline/`.

- [ ] **Step 1: Write `check.py`** starting with `sys.path.insert(0, "<this worktree>/pipeline/src")`; run as
  `SFZMAPS_DATA_DIR=W/pipeline/data SFZMAPS_INPUTS_DIR=W/pipeline/inputs W/pipeline/.venv/bin/python -I <scratchpad>/realpage/check.py`.
  It: fits `join`, `chances`, `JointModel` as `run.fit` steps (a)-(c) do (dev chances, no GPU); then decides
  1964 `20180102105639444-p05` (final heads on W's cached features), 1935 `20180102102853571-p13` (dev logits),
  1935 `20180102102853571-p12` and 1948 `6a` (final heads); writes into the scratchpad only: per page the kept
  share, the four sides (line ids, which `rules.rule_labels` numbers they hold), notches, boxes, `P(cut)`,
  `P(side)`, and a picture of the cut on the scan (thick bright outline, under 8,000 px a side, captioned "RESULT,
  not a training image").
- [ ] **Step 2: Run it.** Expected: 1964 p05 keeps about 71-73% (spec goal 5; the debug's upright cuts kept 71.4-73.1%),
  no slit, its sides on the printed frame; the line holding rule 1107 is no side and no notch edge; on 1935 p13 the
  line holding rule 1293, on 1935 p12 those holding rules 157 and 259, on 1948/6a the one holding rule 1 are no side
  and no notch edge.
- [ ] **Step 3: Append the results** (numbers, not paths) to the feasibility report and commit it:
  `frame: the joint decision on 1964 sheet 4 and the four long map lines`.
- [ ] **Step 4: Gate.** The coordinator sends the owner the 1964 sheet 4 picture (as a file, with its caption and
  what it is for) and the expected-vs-got lines. If any expectation fails, debug it (root cause with evidence)
  before Task 12; do not change a number to make it pass.

---

### Task 12: Build on this worktree and the owner's pictures (only after the coordinator's go)

Runs only in `/Users/sbuss/workspace/sfzoning/.claude/worktrees/frame-finder-fix`, only after the coordinator says
go. GPU: one process at a time.

**Files:**
- Modify: `pipeline/src/sfzmaps/frame/look.py` (`compare_series`), `pipeline/tests/test_frame_look.py`
- Possibly commit: `pipeline/dvc.lock` (only if the build records it)

**Interfaces:**
- Produces: `look.compare_series(series: str, old: Path, new: Path, path: Path) -> Path`: per page of the series,
  today's cut (`old/<series>/<sheet>/outside.png`) beside the new one (`new/...`), thick bright outlines, the chosen
  notches and removed boxes drawn from `outline.json["shape"]`, each cell captioned with sheet and `P(cut)`; the
  whole picture under 8,000 px a side and titled "RESULT, not a training image".

- [ ] **Step 1: Test and implement `compare_series`.**

```python
def test_compare_sheet_stays_under_8000_px_and_draws_both_cuts(tmp_path):
    p = look.compare_series("s", old, new, tmp_path / "s.jpg")
    w, h = Image.open(p).size; assert max(w, h) < 8000
    # the cell's left half shows the old cut's outline colour where only the old cut has an edge, the right the new
```
  Run `cd pipeline && uv run pytest tests/test_frame_look.py -q`; commit `frame: today's cut beside the new one, per series`.
- [ ] **Step 2: Check for other GPU work and builds:**
  `pgrep -fl "sfzmaps|dvc|torch" ; lsof /tmp/sfzmaps-mps.lock` - wait until nothing else holds the GPU. Do not commit
  while a build runs.
- [ ] **Step 3: Fit and score** (fits the heads, since the training labels grew from 51 to 54, then the joint model):
  `cd pipeline && SFZMAPS_MAX_USD=0 pixi run uv run sfzmaps frame --dev` then
  `SFZMAPS_MAX_USD=0 pixi run uv run sfzmaps frame --test`. Keep both tables (dev = held out one sheet at a time;
  test = the 24 test pages, reported only; say that `1980/20180102115319417-p02` shares the sheet-1 inset layout
  with training pages).
- [ ] **Step 4: Record and build:** check the exact form with `uv run sfzmaps build --help`, then
  `SFZMAPS_MAX_USD=0 pixi run uv run sfzmaps build --dry-run --force frame-model frame` and confirm it plans only
  `frame-model` and `frame` (never an `edition-*` or `period-*` stage); then the same without `--dry-run`.
- [ ] **Step 5: Every other series:** one call, so one GPU turn:
  `SFZMAPS_MAX_USD=0 pixi run uv run sfzmaps frame --predict-only --series 1960 --series 1964 ...` for every series in
  `data/work` not placed by `main` (`place.switch.placed_series()` names those).
- [ ] **Step 6: Pictures and list:** for each series `look.compare_series(S, W/pipeline/data/frame,
  pipeline/data/frame, pipeline/data/frame/look/compare/S.jpg)`; and the list of every page by `P(cut)`, least
  certain first, from each page's `outline.json["probability"]`, written to `pipeline/data/frame/look/compare/least-certain.txt`.
- [ ] **Step 7: Commit** `pipeline/dvc.lock` only if the build changed it (`git status` shows it), after the build has
  finished: `frame: record the joint-decision frame model and cuts`. Never commit `pipeline/data/`.
- [ ] **Step 8: Hand back** the pictures (as files, each with "RESULT, not a training image" and what it shows), the
  least-certain list's top 20, the dev and test tables beside today's scores, and the run's spend (`$0`). No push, no PR.
