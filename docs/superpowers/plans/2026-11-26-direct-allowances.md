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
  bootstrap 95% interval, and a two-group fit of the errors in the cell (drawn well / badly, two Rayleighs and their
  share, as `fit_distances3` without the background), which is the smoothed density Task 3 uses (red team: raw
  cells at large r are sparse; a kernel would add a picked bandwidth).
- Codes are made with the locate step's own rule (C, D among the crossings nearest AB's middle, every candidate up to
  8), not at random (red team: the spread depends on the code's shape, so measure the codes that will be used).
- "Real" crossings include the badly drawn ones (`fit_distances3`'s real chance > 1/2), so the tails are measured,
  not cut.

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
  sheet's two street directions (block = the median map-crossing spacing along that direction); (b) turned 90, 180
  and 270 degrees about the sheet's centre and scaled x2 and x1/2 (red team: a grid lines up with itself under these
  too); (c) look-alike codes: for codes of real crossings, map quads elsewhere in the city whose code lies within the
  measured code tolerance (from Task 1's 4-point spread), placed from those (the kind that fooled spike B).
- Two scores per placement, compared: crossings only, and crossings plus streets (each scan street between two
  matched crossings lands on a map street between their partners; spike B's term). The literature matches
  junctions and the arcs between them together (Lei & Lei 2024; Zhang et al. 2012); measure whether streets separate
  right from wrong better, on the same placements.
- Produces `calibration.json`: per sheet, the score distributions of right placements (codes of real crossings) and
  wrong ones (by kind); the measured chance that a wrong placement reaches a score (the empirical null); the
  expected number of false acceptances at a score when N candidates are tried, N x that chance (the a-contrario
  "number of false alarms", Moisan & Stival 2004), with N the candidate counts spike B logged; the share of wrong
  ones at or above 10^9; and the calibrated odds (right density / wrong density, both measured).

- [ ] **Step 1: Failing test** `test_one_block_shift_scores_below_right`: synthetic grid with one diagonal street and
  per-crossing errors at sd 5 ft: the right placement's score exceeds every one-block shift's.
- [ ] **Steps 2-4:** fail, implement, pass.
- [ ] **Step 5:** run on both sheets (side by side, logged).
- [ ] **Step 6:** picture: the two score distributions (right vs each wrong kind), the 10^9 line marked.
- [ ] **Step 7:** commit `spike: how often a wrong placement scores well`.

### Task 4: Held-out check of the calibration

- [ ] **Step 1:** on 1921 downtown (`094142210`) and Section 2 (`094149543`), the two sheets spike B placed wrongly,
  score right placements and the same wrong kinds (today's placement says which crossing is which, for labels only),
  with Tasks 1-3's numbers unchanged. Report whether the calibrated rule (number of false alarms under 1) accepts any
  wrong placement there, and how many right ones it accepts. Commit `spike: calibration checked on held-out sheets`.
- [ ] **Step 2: STOP.** Send the owner the three pictures and a short table: allowance by distance, neighbour count,
  wrong placements at or above 10^9 and the calibrated odds. Wait for his go before locating any sheet.

---

## Next (owner, 2026-11-26: "Yes I agree")

Measured outcome of Tasks 3-4: against chance, wrong placements reach 10^9 on an even grid; head to head (each
placement against its own one- and two-block shifts, three turns and two scales) a threshold set at the largest wrong
margin on the training sheets (e^88.5, crossings + streets) accepted no wrong placement on the held-out sheets (0 of
180 each) and 80-87% of right ones. So:

- **Locate** (`locate.py`): scan codes (A, B with |AB| from 2 to 6 of the scan's median crossing spacing, C, D among
  the 8 nearest AB's middle) against today's codes in the bands of the same relative size; scan codes tried fewest
  look-alikes first; each candidate's chance score must reach the training right placements' lowest 5th percentile
  (measured) before its rivals are scored; accepted when it beats its own rivals and the best different candidate
  so far by more than the threshold. Engineering limit: 30 minutes of candidates per sheet (logged; "not placed" if
  reached).
- **Grow**: matches seeded from the accepted placement, then outward from the 7 nearest matched crossings (Task 2),
  each matched when more likely real than extra; a final pass through a TPS of all matches, labels counted.
- **Place the 8 sheets** in the spike root, warp, score in feet, pictures: as the street-crossing plan's Task 3.
