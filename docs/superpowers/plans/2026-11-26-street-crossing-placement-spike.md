# Street-Crossing Placement Spike Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Place the 8 sheets #76 has read all at once from the crossings read off #76's street marking, match every
crossing to today's or a retired street crossing (or neither), and report how good the placements are.

**Architecture:** Spike code in `pipeline/scripts/spikes/corner-placement-2026-11-25/`: `streetgraph.py` (exists:
crossings), `geom.py` (shared geometry), `allowances.py` (Task 1), `locate.py` (Task 2), `place_sheet.py` (Task 3).
Results go into the spike root as `transform.json` / `refine.json` / `warped.tif`, so `sfzmaps warp` and
`sfzmaps place measure | warped` run on them unchanged. Supersedes `2026-11-25-crossing-placement-spike.md`
(its Tasks 1-2 are done; their block-corner detector is dropped).

**Tech Stack:** Python 3, numpy, scipy (`cKDTree`, `linear_sum_assignment`), scikit-image, skan 0.12.2 (BSD, via
`uv run --with skan==0.12.2`, no lockfile change), shapely; pytest.

**Spec:** `docs/superpowers/specs/2026-11-25-crossing-placement-design.md`

## Global Constraints

- $0, no API calls; `SFZMAPS_MAX_USD=0` on every pipeline run.
- Writes only to `pipeline/data/place/corner-spike/` and the spike root `pipeline/data/find/trial/corner-spike/finder/`
  (`SFZMAPS_DATA_DIR` = that root for pipeline commands). Never today's `data/work`, `data/warp`, `data/out`.
- Nothing in `src/`; no dependency added to `pyproject.toml`.
- **No placeholder numbers.** Every number is measured (Task 1 writes it to `allowances.json` with how), set by the
  owner (accept at odds 10^9 to 1), or an engineering limit tagged `# engineering:` with why it should not change
  answers. The report lists all of them.
- Tests: only the spike's (`uv run --with skan==0.12.2 pytest scripts/spikes/corner-placement-2026-11-25 -q`).
- Synthetic test numbers are drawn from `allowances.json` (measured), copied into the test with their source.
- Warps on the CPU (`SFZMAPS_WARP_DEVICE=cpu`), sheets in parallel, one process each.
- Pictures under 8,000 px a side, bright and thick; each sent with what it is for (input or result).

## Review Focus

1. A sheet where no candidate reaches the odds: `locate` returns None, the sheet is reported "not placed", the run
   goes on (Task 2 test `test_too_few_crossings_is_none`; Task 3 handles None).
2. An even-grid-only crop: odds may be overstated; the best rival's odds are recorded (Task 2 test
   `test_all_grid_reports_rival`).
3. One wrong early match must not drag its neighbours (Task 2 test `test_grow_one_wrong_match_does_not_spread`).
4. A today crossing with an alley arm the print lacks still matches (Task 2 test `test_arm_missing_still_matches`).
5. The mixture fits in Task 1 must recover known spreads from synthetic draws, or every later number is off
   (Task 1 tests).

## Numbers

| Number | Source |
|---|---|
| "Street" = #76's street chance > 1/2 | #76's own even-odds point |
| Lettering holes vs blocks | measured per sheet (Otsu on log hole area) |
| Bump length, crossing merge length | the street's own width at that spot |
| Crossing precision, extra share | Task 1, mixture fit (Rayleigh + nearest-neighbour background) |
| Drift with distance | Task 1, local fits on matched pairs |
| Arm direction spread, arm miss / extra | Task 1, mixture fit (von Mises + unpaired) |
| Distance today's arms are read at | Task 1: where the scan reads its arms, in ft, median |
| Retired segment lying on an active street | Task 1: split of their distances to active streets (Otsu) |
| Code sizes (bands of AB length) | from 2x today's median crossing spacing in sqrt(2) steps; top band: engineering (index memory, 20 M codes per band) |
| C, D from the m crossings nearest AB's middle | Task 2: theory (a code survives only if all 4 crossings are found: q^4, Lang et al. 2010) checked by Monte Carlo on today's map; the smallest m whose success rate is within the best m's 95% interval |
| Scan AB lengths | 2x the scan's median crossing spacing to half the page diagonal (from the scan) |
| Accept at odds 10^9 to 1; drop at 10^-9 | owner ("stop with the first candidate with overwhelming odds"); drop mirrors it |
| Rivals checked after acceptance | engineering, report only: 100 |
| Ring fit from the k nearest matched | Task 1: theory (noise falls as 1/k, bending grows with the k-th neighbour's distance; k* minimises their sum with the measured precision, drift and crossing density) checked by leave-one-out prediction on the training sheets |
| Search reach 4 allowances | engineering (beyond it a Gaussian's weight is under 0.04%) |
| Counting radius in reports | 32 ft, counting only, as before |

---

### Task 1: Allowances, measured

**Files:** Create `geom.py`, `allowances.py`; Modify `test_spike.py`; Delete `spike.py` and `crossings.py` (the
corner versions; git keeps them) and move `look.py`'s `reference` command into `allowances.py`.

**Interfaces:**
- Produces in `geom.py`: `similarity(P, W) -> (s, theta, t)`, `apply(s, theta, t, P) -> W` (from the corner spike),
  `pair_arms(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int, float]]` (one-to-one by smallest angle,
  `scipy.optimize.linear_sum_assignment`; (i, j, |difference|)).
- Produces in `allowances.py`: `fit_distances(d: np.ndarray, rho: np.ndarray) -> (sigma, extra, resp)`;
  `fit_arms(diffs: np.ndarray, n_today: int, n_scan: int) -> (sigma_arm, arm_miss, arm_extra)`;
  `measure() -> dict` writing `data/place/corner-spike/allowances.json` with keys `sigma_crossing_ft`,
  `drift_ft_per_ft`, `sigma_arm_rad`, `extra`, `arm_miss`, `arm_extra`, `arm_read_ft`, `retired_split_ft`, each
  sheet's values, and how each was measured; `reference() -> dict` (today's and retired crossings, as before but with
  `arm_read_ft` and `retired_split_ft`) writing `reference.pkl`.

- [ ] **Step 1: Write the failing tests**

```python
def test_fit_distances_recovers_drawn_spread():  # 4,000 draws: 70% Rayleigh(sigma=3 ft), 30% nearest-neighbour
    # distances of random points among crossings at density rho = 6e-6 / sq ft: sigma within 10% of 3, extra
    # within 0.03 of 0.30
def test_fit_arms_recovers_spread_and_misses():  # arm pairs with differences von Mises(sigma 3 deg), 15% of
    # today's arms unpaired, 10% of scan arms unpaired: sigma_arm within 15%, arm_miss within 0.03, arm_extra 0.03
def test_pair_arms_one_to_one():  # a = [0, 90, 180] deg, b = [92, 1] deg: pairs (0,1) and (1,0), 180 unpaired
```

- [ ] **Step 2: Run; expected FAIL** (modules missing).
- [ ] **Step 3: Implement.** `fit_distances`: EM over `p(d) = (1-e) d/s^2 exp(-d^2/2s^2) + e 2 pi rho d
  exp(-pi rho d^2)`, rho per crossing = today's crossings per sq ft within the sheet's placed footprint.
  `fit_arms`: EM over differences, von Mises (kappa = 1/sigma^2) against uniform on [0, pi] for pairs that are not
  real; miss / extra = expected unpaired shares. `measure()`: for 2000 p08 and 1921 Section 12, `streetgraph`
  crossings placed by #76 trial's `transform.json` (`data/find/trial/all-pieces/finder/work/<sid>/`), nearest
  reference crossing distances -> `fit_distances`; pairs with responsibility > 1/2 -> drift (the corner spike's
  `drift_fit`, moved into `allowances.py`) and arm differences -> `fit_arms`; `arm_read_ft` = median over matched
  crossings of (the scan's arm read distance in px x the local ft per px); the larger of each figure over the two
  sheets is used. `retired_split_ft`: each inactive segment's median distance to the nearest active street (points
  every 10 ft), Otsu on log(distance + 1 ft).
- [ ] **Step 4: Run tests; expected PASS.** Then run `measure` and `reference`; print every figure per sheet.
- [ ] **Step 5: The ring fit's neighbour count k.** Theory: predicting a crossing from a scale-turn-position fit to
  its k nearest matched neighbours has squared error E(k) = sigma^2 (1 + 4/k) + (drift x r_k)^2, where the noise
  term is the fit's 4 parameters spread over k points and r_k = sqrt(k / (pi rho)) is the k-th neighbour's typical
  distance at crossing density rho. With the measured sigma, drift and rho, k* = argmin E(k). Check: on each
  training sheet's matched pairs (responsibility > 1/2), leave each crossing out, predict it from its k nearest
  others for k = 2..20, and plot the measured median error beside E(k). Use the measured minimum; report whether
  theory and measurement agree (if they differ by more than the measured curve's 95% interval at k*, say so and
  stop for the owner). Write `ring_k` (and both curves) into `allowances.json`; picture of the two curves.
- [ ] **Step 6: Commit** `spike: allowances measured on two sheets; reference crossings rebuilt with them`.

### Task 2: Locate the sheet, then every crossing

**Files:** Create `locate.py`; Modify `test_spike.py`.

**Interfaces:**
- Consumes: `allowances.json`, `reference.pkl` (Task 1); `streetgraph.street_crossings` output (`xy` page px y up,
  `arms`, `width_px`); `geom` (Task 1).
- Produces: `build_index(ref, allow) -> dict` (saved `index.pkl`); `locate(scan, page_shape, index, ref, allow) ->
  dict | None` with `s, theta, t, log_odds, tried, rival_log_odds, matched` (scan index -> ref index, chance > 1/2);
  `grow(scan, ref, allow, located) -> list[dict]` (per scan crossing: `label` today / retired / neither, `ref`,
  `chance`), plus `changed_by_final_pass: int`.

- [ ] **Step 1: Write the failing tests** (a synthetic city builder in the test: street centre lines on a grid plus a
  diagonal and one 5-way, its crossings and arms as a reference dict; a scan made from it by a similarity plus
  drawn errors, extras and missing arms at `allowances.json`'s measured values)

```python
def test_locate_turned_scaled_crop():  # crop with the 5-way, 4.7 ft/px, turned 2 deg: page centre within 30 ft
def test_all_grid_reports_rival():  # grid-only crop: rival_log_odds is recorded (not None)
def test_too_few_crossings_is_none():  # 3 scan crossings: None
def test_grow_follows_shifted_patch():  # one quadrant shifted 40 ft: >= 90% of its crossings matched right
def test_grow_retired_and_neither():  # a retired street's arm on the print: "retired"; a crossing in neither: "neither"
def test_grow_one_wrong_match_does_not_spread():  # one seed matched one block off: neighbours right, it is relabelled
def test_arm_missing_still_matches():  # today's crossing has an alley arm the print lacks: still matched
```

- [ ] **Step 2: Run; expected FAIL.**
- [ ] **Step 3: Implement `build_index` and `locate`.** Codes: A, B the widest pair, C, D the 4 nearest crossings to
  AB's middle inside AB's circle, every ordering, per band (Numbers table). A code match weighs the 4 crossings'
  places (allowance at |AB|) and arms (soft: pair, miss, extra at the measured rates). Candidates ordered by
  lookalikes (today codes within the tolerance), fewest first. The check: Astrometry.net's ratio over the scan's
  other crossings, nearest the code first, allowance `sqrt(sigma^2 + (drift r)^2)`; accept at 10^9, drop at 10^-9;
  then 100 more candidates checked for the rival (report only).
- [ ] **Step 4: Implement `grow`.** Seed: `matched`. Repeatedly the unmatched crossing nearest the matched set,
  predicted by a similarity fitted to its `ring_k` (Task 1) nearest matched crossings, each weighted by its own match chance;
  candidates within 4 allowances; chance of each = Gaussian x arm term, against `extra` x uniform for "neither";
  the largest wins. Final pass: TPS (`config.TPS_SMOOTHING`) through all matches, every crossing labelled again;
  count the changes.
- [ ] **Step 5: Run tests; expected PASS.**
- [ ] **Step 6: The code's m (C, D drawn from the m crossings nearest AB's middle).** Theory: a code is found only
  if all 4 of its crossings are found on the scan (chance q^4, q = the measured share of crossings found) and C, D
  are still among the scan's m nearest to AB's middle when some crossings are missed or extra; a larger m keeps
  more codes through misses but grows the index as m(m-1). Check by Monte Carlo on today's map: 200 crops of
  today's crossings the size of the training sheets, each turned into a "scan" with crossings dropped, added and
  moved at the measured rates; for m = 2..8 the share located correctly (page centre within one street width)
  with its 95% interval, the index size and the time. Use the smallest m whose share lies within the best m's
  interval (cheapest among equals); write `code_m` with the curves into `allowances.json`; picture of the curve
  beside the q^4 prediction.
- [ ] **Step 7: Commit** `spike: locate the sheet all at once, then every crossing; code size measured`.

### Task 3: The 8 sheets, placed and scored

**Files:** Create `place_sheet.py`.

**Interfaces:** Consumes Tasks 1-2. Produces per sheet `data/place/corner-spike/<series>/<sheet>.json` (counts, time,
odds, rival odds, labels, final-pass changes) and in the spike root `transform.json` (origin auto, TPS through matched
crossings), `refine.json` (inlier = matched, no_equivalent = neither), `warped.tif` (`runner._warp_checked`).

- [ ] **Step 1: Run all 8 in parallel**, one process each:
  `SFZMAPS_DATA_DIR=<root> SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python .../place_sheet.py
  <series>/<sheet>` for 1921 `094142210`, `094149543`, `094348509`, `100525362`; 1960 `1`, `7`; 2000 zoning
  `p07`, `p08`. A sheet not placed writes its record and no transform.
- [ ] **Step 2: Warp** per series in parallel: `SFZMAPS_DATA_DIR=<root> SFZMAPS_WARP_DEVICE=cpu pixi run uv run
  sfzmaps warp <series>`.
- [ ] **Step 3: Score and picture** per series in parallel: `sfzmaps place measure <series> <sheets> --against
  before-warp`, the same `--against today`, `sfzmaps place warped ... --placement today`; and on each warped
  picture the matched crossings as big dots (today green, retired blue, neither red).
- [ ] **Step 4: Look** at every picture (whole sheet, worst and busiest places) before writing about it.
- [ ] **Step 5: Write** `docs/research/street-crossing-placement-spike-2026-11-26.md`: per sheet (training / held
  out) placed or not, time, odds, rival odds, crossings today / retired / neither, final-pass changes, feet median /
  90th percentile / sides measured before and after the warp, share matched by distance from the code (2,000 ft
  rings); every number of the Numbers table with its measured value. Commit with the code.
- [ ] **Step 6: Send** the table and pictures (results, each with what to look at).
