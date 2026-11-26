# Crossing Placement Spike Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Place the 8 sheets #76 has read all at once from their street crossings, match every crossing to today's
or a retired street crossing (or neither), and report how good the result is.

**Architecture:** One spike script (`spike.py`, reworked from the corner version) with commands `crossings`,
`reference`, `spreads`, `index`, `place`, `pictures`; small synthetic tests beside it. Results are written into the
spike root as `transform.json` / `refine.json` / `warped.tif`, so `sfzmaps warp` and `sfzmaps place measure|warped`
run on them unchanged.

**Tech Stack:** Python 3, numpy, scipy (`cKDTree`), shapely (`STRtree`), geopandas; pytest for the spike's tests.

**Spec:** `docs/superpowers/specs/2026-11-25-crossing-placement-design.md`

## Global Constraints

- $0, no API calls; `SFZMAPS_MAX_USD=0` on every run.
- Writes only to `pipeline/data/place/corner-spike/` and the spike root `pipeline/data/find/trial/corner-spike/finder/`
  (`SFZMAPS_DATA_DIR` = that root for the pipeline commands). Never today's `data/work`, `data/warp`, `data/out`.
- Spike code stays in `pipeline/scripts/spikes/corner-placement-2026-11-25/`; nothing in `src/`.
- Fixed numbers are tagged `# engineering:` with the reason (spec, design calls 2-5). Odds 10^9 to 1 to accept,
  10^-9 to drop (Astrometry.net).
- Tests: only the spike's own (`uv run pytest scripts/spikes/corner-placement-2026-11-25 -q`), never the full suite.
- Warps on the CPU (`SFZMAPS_WARP_DEVICE=cpu`), sheets in parallel, one process each.
- Pictures under 8,000 px a side, whole blocks or big dots in bright colours; each sent with what it is for.

## Review Focus

1. A 5- or 6-way crossing (Market) is one crossing with 5 or 6 arms, not two or three: test in Task 1.
2. A crossing at the page's edge or frame cut, with only one or two corners seen, still gets a centre if a corner can
   look across; otherwise none, never a centre on the paper's edge: test in Task 1.
3. A today crossing whose retired street once added an arm exists twice (today's arms, and all arms as retired); a
   print showing the old arm matches the retired one: test in Task 4.
4. A patch shifted 40 ft from the rest of the sheet is followed by the ring fit: test in Task 4.
5. A sheet where no candidate reaches the odds records "not placed" and the run goes on: Task 5.

---

### Task 1: Crossings on the scan

**Files:** Modify `spike.py` (replace the corner code); Create `test_spike.py` (both in the spike folder).

**Produces:** `scan_crossings(blocks_file: dict) -> dict` with `xy` (n, 2) page px, y up; `arms` list of arrays of
directions (radians); `n_corners` (n,); and `street_px` (float).

- [ ] **Step 1: Write the failing tests** (synthetic blocks, a street 60 px wide):

```python
def test_grid_crossing_is_one_with_four_arms():  # 3 x 3 square blocks: the 4 inner crossings, 4 arms each, centres
    # within 1 px of the street centre-line crossings
def test_t_and_bend():  # a T (3 blocks) gives 3 arms; an L bend of one street gives 2 arms at the bend's angle
def test_market_five_way():  # 5 blocks round one point (a grid crossing cut by a diagonal street): one crossing,
    # 5 arms, centre within 2 px of the point
def test_no_facing_block_no_centre():  # a corner with nothing across within 3 street widths gives no crossing
```

- [ ] **Step 2: Run them; expected FAIL** — `uv run pytest scripts/spikes/corner-placement-2026-11-25 -q`
- [ ] **Step 3: Implement.** Every outline corner (turn > 30 deg, both edges >= `linework.MIN_EDGE_STREET_FRAC` x
  street width); its outward bisector; a ray to the first other outline within 3 street widths (shapely `STRtree`);
  the guess = the midpoint. Guesses joined when within a third of their look-across distance (connected groups); a
  crossing = the group's mean, its arms = its corners' side directions grouped within 3 direction spreads (the
  measured spread from Task 3 once it exists; 2 deg until then, tagged).
- [ ] **Step 4: Run the tests; expected PASS.**
- [ ] **Step 5: Commit** `spike: crossings from #76's block corners`.

### Task 2: Crossings on the map, and the first look

**Produces:** `reference_crossings(streets) -> dict` with `xy` (m, 2) ft, `arms`, `status` ("today" | "retired");
file `data/place/corner-spike/reference.npz`; command `reference`.

- [ ] **Step 1: Implement.** Group segment ends by node id (`f_node_cnn`, `t_node_cnn`); position = the mean of the
  ends; each arm's direction from the segment's first 50 ft. A node is a crossing when it has 3+ arms, or 2 arms
  bending more than 30 deg. Today's from active segments only; retired = every node with an inactive arm, with all
  its arms.
- [ ] **Step 2: Run** `uv run python .../spike.py reference`; print counts by status and by number of arms.
- [ ] **Step 3: Pictures for the owner** (command `pictures --look`): (a) two scans with their crossings as big dots
  coloured by number of arms: 1921 downtown `094142210` (Market) and 1921 Section 12 `100525362` (hatched);
  (b) the city with today's crossings in grey and retired segments and crossings in bright red.
- [ ] **Step 4: Commit** `spike: today's and retired street crossings`.
- [ ] **Step 5: STOP.** Send the pictures (SendUserFile; caption: inputs, not results; what to look for: Market's
  5- and 6-way crossings, crossings missed on hatching, where retired streets are). Wait for his go.

### Task 3: Allowances, measured

**Produces:** `spreads()` writing `data/place/corner-spike/spreads.json`: per training sheet and the larger of each:
`sigma_crossing_ft`, `drift_ft_per_ft`, `sigma_arm_rad`, `extra`.

- [ ] **Step 1: Implement.** For p08 and Section 12 (#76 trial finder arm `transform.json`): scan crossings placed by
  that TPS; matched = nearest today crossing with the same number of arms within 3.03 x its Rayleigh spread
  (measuring only); `sigma_crossing_ft` from their distances; drift from local fits (as the corner version's
  `drift_fit`, on crossings); arm spread from the matched arms; `extra` = share unmatched.
- [ ] **Step 2: Run** `spreads`; print both sheets' figures.
- [ ] **Step 3: Commit** `spike: allowances on crossings`.

### Task 4: Where the sheet sits, and every crossing

**Produces:** `index()` (codes of today's and retired crossings, 5 bands of 700-4000 ft, C and D the 4 crossings
nearest AB's middle inside AB's circle, every ordering); `locate(scan, ref, sp) -> dict | None` (scale, turn, shift,
odds, candidates tried); `grow(scan, ref, sp, start) -> list[dict]` (per scan crossing: label today / retired /
neither, the reference index, chance).

- [ ] **Step 1: Write the failing tests** (synthetic city from Task 1's builder, allowances from `spreads.json`):

```python
def test_locate_turned_scaled_crop():  # a crop with one 5-way crossing, scale 4.7 ft/px, turn 2 deg, drawn errors:
    # placement's page centre within 30 ft of the truth
def test_grow_follows_shifted_patch():  # one quadrant of the crop shifted 40 ft: grow() matches >= 90% of that
    # quadrant's crossings to the right reference crossing
def test_grow_retired_and_neither():  # the print shows a retired street's arm: labelled "retired" at that crossing;
    # a crossing in no reference: "neither"
```

- [ ] **Step 2: Run them; expected FAIL.**
- [ ] **Step 3: Implement `locate`** as the corner version's candidate loop and check, on crossings: the code filter
  compares the 4 crossings' arm counts and arm directions in the AB frame; the check's allowance is
  `sqrt(sigma^2 + (drift r)^2)`, r = distance from the code; first candidate past 10^9 accepted.
- [ ] **Step 4: Implement `grow`**: matched set = the code's crossings and those the check matched within 1,000 ft
  of the code (engineering: near enough that the drift is a few ft); then repeatedly the unmatched crossing nearest the
  matched set: predicted by a scale-turn-position fit to its 6 nearest matched ones, allowance `sqrt(sigma^2 + (drift
  r)^2)` with r its mean distance to them; candidates = reference crossings within 4 allowances with the same arm
  count; chance of each = Gaussian x arm agreement, against `extra` x uniform for "neither"; the largest chance wins.
- [ ] **Step 5: Run the tests; expected PASS. Commit** `spike: locate the sheet, then every crossing`.

### Task 5: The 8 sheets

- [ ] **Step 1: Place all 8**, in parallel: `SFZMAPS_DATA_DIR=<root> pixi run uv run python .../spike.py place
  <series>/<sheet>` each. Writes per sheet `data/place/corner-spike/<series>/<sheet>.json` (counts, time, odds,
  labels), and in the root `transform.json` (TPS through the matched crossings, `config.TPS_SMOOTHING`),
  `refine.json` (matches: inlier = matched; neither = no_equivalent), `warped.tif`.
- [ ] **Step 2: Warp** per series in parallel: `SFZMAPS_DATA_DIR=<root> SFZMAPS_WARP_DEVICE=cpu pixi run uv run sfzmaps
  warp <series>`.
- [ ] **Step 3: Score and picture** per series in parallel: `place measure <series> <sheets> --against before-warp`,
  the same `--against today`, `place warped ... --placement today`; and `spike.py pictures` (crossings by label on
  the warped scan: today green, retired blue, neither red).
- [ ] **Step 4: Look** at every picture (whole sheet, then the worst and busiest places).
- [ ] **Step 5: Write** `docs/research/crossing-placement-spike-2026-11-25.md`: one table (sheet, training/held out,
  placed, time, crossings today / retired / neither, ft median / p90 / sides, before and after the warp) and what the
  pictures show. Commit with the spike.
- [ ] **Step 6: Send the owner** the table and the pictures (each captioned as a result, with what to look at).
