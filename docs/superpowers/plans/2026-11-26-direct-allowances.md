# Direct Allowances and Odds Calibration Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (the owner chose inline execution).
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure, directly and the way the placement uses them, (1) how far a right crossing lands at each distance
from the code that placed the sheet, (2) how many neighbours the ring fit should use, and (3) how often a WRONG
placement scores as well as a right one; then stop and show the owner.

**Architecture:** One spike module `direct.py` beside `allowances.py` in
`pipeline/scripts/spikes/corner-placement-2026-11-25/`. It reuses `allowances.prep()` (street-only measurements,
already saved in `prep.pkl`), `fit_distances3` (which found crossings are real) and `fit_arms`. No model of the
paper's bending: the spike measures the quantity each step uses. Replaces the parametric field fit (`fit_field`,
`fit_pairs`, `ring_curve`'s theory), which ran away on 2000 p08 (owner, 2026-11-26: "Make a plan to try that").

**Tech Stack:** numpy, scipy (`cKDTree`), skan 0.12.2 via `uv run --with`; pytest.

**Spec:** `docs/superpowers/specs/2026-11-25-crossing-placement-design.md` (Numbers: measured, never guessed).

## Global Constraints

- $0; no API calls; CPU only; nothing under `src/`; no commits during a running build.
- Every run prints a timestamped progress line per step; the two training sheets run as separate processes side by
  side; no time estimates given to the owner.
- Training sheets: 2000 zoning p08 and 1921 Section 12 (`20180102100525362`), placed by #76 trial's
  `transform.json` (the only use of an old placement: saying which crossing is which on the training sheets).
- Fixed numbers are tagged `# engineering:` with why they cannot change answers, and listed in the report.
- Tests: `uv run --with skan==0.12.2 pytest scripts/spikes/corner-placement-2026-11-25 -q`.

## Review Focus

1. A distance band with too few samples must say so (count and interval), never report a bare number.
2. The "wrong placements" must include the dangerous kinds: one block off along the grid, and look-alike codes at
   another place; random placements alone would make the odds look better than they are.
3. Duplicate matches (two found crossings matched to one map crossing) must not count twice.

---

### Task 1: The allowance, measured directly

**Files:** Create `direct.py`; Modify `test_spike.py`.

**Interfaces:**
- Produces `real_matches(sid) -> dict` (`P` scan points y up, `W` their map crossings, `idx` one-to-one: a map crossing
  keeps its nearest found crossing), saved per sheet.
- Produces `allowance_table(P, W, bands_ft, r_edges_ft, codes_per_band, rng) -> dict`: for codes drawn from real
  crossings (A, B the widest pair with |AB| in the band; C, D drawn at random among the real crossings inside AB's
  circle), the similarity fitted to the 4, and every other real crossing's landing error |pred - W| (ft) by its
  distance r from the code's centre; per (band, r bin): count, median, 90th and 99th percentiles, each with a
  bootstrap 95% interval.

- [ ] **Step 1: Failing test** `test_allowance_table_recovers_known_spread`: a synthetic sheet (400 crossings, a
  similarity plus per-crossing errors drawn at sd 5 ft, no bending): every (band, r bin) with >= 200 samples has a
  median within its interval of the 2-D Gaussian's median for code-fit error plus 5 ft noise (computed exactly for
  4-point similarity fits), and the median grows with r.
- [ ] **Step 2: Run; FAIL.** Step 3: implement. Step 4: run; PASS.
- [ ] **Step 5: Measure** on both training sheets (side by side, logged). Bands: the old plan's (2x today's median
  crossing spacing, sqrt(2) steps). r bins: quantiles of r (20). `codes_per_band`: increase until every cell's
  median interval is under 1 ft or the band's codes run out (logged).
- [ ] **Step 6: Picture** per sheet: median and 90th percentile against r, one line per band, with intervals.
- [ ] **Step 7: Commit** `spike: the allowance measured directly`.

### Task 2: The ring fit's neighbour count, measured directly

**Interfaces:** Produces `ring_measured(P, W, ks) -> dict` (per k: median |error| with bootstrap 95% interval and
90th percentile; leave-one-out, similarity from the k nearest real crossings) and `pick_k(curve) -> int` (the
smallest k whose median lies inside the best k's interval).

- [ ] **Step 1: Failing test** `test_pick_k_smallest_equivalent`: curve {2: 9 [8,10], 3: 7 [6.5,7.5], 4: 6.1
  [5.6,6.6], 5: 6.0 [5.5,6.5], 6: 6.05 [5.6,6.5]} -> 4.
- [ ] **Steps 2-4:** fail, implement (move the measured half of `ring_curve`), pass.
- [ ] **Step 5:** run on both sheets; `ring_k` = the larger of the two sheets' picks; write it with both curves into
  `allowances.json`. Commit `spike: neighbour count measured directly`.

### Task 3: How often a wrong placement scores well

**Interfaces:**
- Produces `check_score(scan, ref, placement, allowance) -> float`: Astrometry.net's log odds over the scan's other
  crossings, nearest the code first, the landing-error density taken from the Task 1 table (per band and r bin;
  a 2-D density from the measured |error| distribution), against the extra share times a uniform background.
- Produces `wrong_placements(sid) -> list`: (a) the right placement shifted one and two blocks along each of the
  sheet's two street directions (block = the median map-crossing spacing along that direction); (b) look-alike codes:
  for codes of real crossings, map quads elsewhere in the city whose code lies within the measured code tolerance
  (from Task 1's 4-point spread), placed from those.
- Produces `calibration.json`: per sheet, the score distributions of right placements (codes of real crossings) and
  wrong ones (by kind), the share of wrong ones at or above 10^9, and the calibrated odds as a function of score
  (right density / wrong density, both measured).

- [ ] **Step 1: Failing test** `test_one_block_shift_scores_below_right`: synthetic grid with one diagonal street and
  per-crossing errors at sd 5 ft: the right placement's score exceeds every one-block shift's.
- [ ] **Steps 2-4:** fail, implement, pass.
- [ ] **Step 5:** run on both sheets (side by side, logged).
- [ ] **Step 6:** picture: the two score distributions (right vs each wrong kind), the 10^9 line marked.
- [ ] **Step 7:** commit `spike: how often a wrong placement scores well`.
- [ ] **Step 8: STOP.** Send the owner the three pictures and a short table: allowance by distance, neighbour count,
  wrong placements at or above 10^9 and the calibrated odds. Wait for his go before locating any sheet.
