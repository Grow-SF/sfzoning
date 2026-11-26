# Corner-Signal Placement Implementation Plan

> **Superseded** by `2026-11-25-crossing-placement-spike.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Place a sheet all at once from the finder's corners: match the scan's corner patterns to today's map,
weighted by how distinctive each place is, and hand the agreeing corners to the existing warp as control points.

**Architecture:** New modules under `pipeline/src/sfzmaps/place/` (corners, patterns, spreads, signal map, vote).
`runner.run_sheet` gets `placer="corners"`, which replaces its `rough` and `refine` stages with one `corners` stage
writing `refine_raw.json`; everything after (changes, score, first warp image, `sfzmaps warp`) is unchanged. The run
happens in a trial data root (`sfzmaps find trial root`), never in today's data.

**Tech Stack:** Python 3, numpy, scipy (`cKDTree`), geopandas/shapely, typer; tests with pytest.

**Spec:** `docs/superpowers/specs/2026-11-25-corner-signal-placement-design.md`

## Global Constraints

- $0: no label or page step may make an API call. Every run sets `SFZMAPS_MAX_USD=0`.
- Never write into today's data (`pipeline/data/work`, `data/warp`, `data/out`); runs use `SFZMAPS_DATA_DIR=<root>`.
- `sfzmaps run` is always given `--sheet` (without it, a full run republishes the series).
- No picked cut-offs where a measured spread or a likelihood decides. The only fixed numbers are tagged
  `# engineering:` with the reason: `BASIS_PARTNERS = 4` (work limit) and the 4-sd search reach.
- Without `--placer corners`, `run_sheet` is unchanged (its existing tests pass untouched).
- Run only the tests of files touched (`uv run pytest tests/test_place_corner*.py tests/test_runner.py`), not the full
  suite.
- Warps for this experiment run on the CPU: `SFZMAPS_WARP_DEVICE=cpu`.
- No commit while a `sfzmaps build` runs (`pgrep -fl "sfzmaps build"` first).
- Pictures: the scan warped onto today's map, today's lines on top; under 8,000 px a side; each sent with what it is
  for. The signal map shades whole blocks (no thin light lines).

## Review Focus

1. A sheet whose corners give no vote at all (too few corners, or nothing matches): `place()` returns `None`, the
   stage records "cannot place", the run goes on to the next sheet. Test in Task 5.
2. A sheet that is all even grid: winner and runner-up nearly tie; the result is still returned with both densities,
   never silently. Test in Task 5.
3. Blocks file corners that are `null`, or a good corner with no outline vertex within 1 px: dropped, counted in the
   log, never a crash. Test in Task 1.
4. Today's blocks that are MultiPolygons, or rings with collinear vertices: corners match `datasf.block_corners`
   exactly. Test in Task 1.
5. The scan's page px have y pointing down, today's ft have y pointing up: a scan and its north-up placement must vote
   with turn near 0, not a mirror. Test in Task 2 (a mirrored copy must not match).

---

### Task 1: Corners with their side directions

**Files:**
- Create: `pipeline/src/sfzmaps/place/corners.py`
- Test: `pipeline/tests/test_place_corner_features.py`

**Interfaces:**
- Produces:
  - `@dataclass Corners: xy: np.ndarray` (N, 2) float64; `sides: np.ndarray` (N, 2) float64, the direction in
    radians, in the corner's own coordinates, from the corner along each of its two block sides (previous vertex,
    next vertex); `block: np.ndarray` (N,) str (today's block number, or the outline index on a scan).
  - `official_corners(blocks: gpd.GeoDataFrame) -> Corners` (feet, EPSG:2227).
  - `scan_corners(blocks_file: dict) -> tuple[Corners, int]` (page px; the int is the count dropped).

- [ ] **Step 1: Write the failing tests**

```python
def test_official_corners_are_block_corners(): # a square, an L-shape, a MultiPolygon of two squares, a ring with a
    # collinear vertex: official_corners(blocks).xy equals datasf.block_corners(blocks) geometry, same order
def test_square_corner_sides():  # unit square ring (0,0),(10,0),(10,10),(0,10): the corner at (10,0) has sides
    # pointing to (0,0) and (10,10): angles pi and pi/2 (to 1e-9), in that order
def test_scan_corners_take_sides_from_outline():  # blocks file: one square outline in px, corners list holding its
    # four vertices, one null corner [None, None], one corner 5 px from any vertex -> 4 corners, dropped == 2
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `cd pipeline && uv run pytest tests/test_place_corner_features.py -v` — Expected: FAIL (module missing).

- [ ] **Step 3: Implement `official_corners` and `scan_corners` in `place/corners.py`**

`official_corners` walks the rings exactly as `datasf.block_corners` does (same `SIMPLIFY_FT`, same
`CORNER_ANGLE_DEG` turn test; import the constants, do not copy them) and records, for each kept vertex, the
directions to the previous and next ring vertex. `scan_corners` matches each good corner to the nearest vertex of the
outlines (`cKDTree` over all outline vertices, within 1 px) and takes that vertex's two neighbours on its ring.

- [ ] **Step 4: Run the tests** — Expected: PASS.

- [ ] **Step 5: Commit** — `git add pipeline/src/sfzmaps/place/corners.py pipeline/tests/test_place_corner_features.py`,
  message `place: corners with the directions of their two block sides`.

### Task 2: Patterns, the match chance and the city index

**Files:**
- Create: `pipeline/src/sfzmaps/place/patterns.py`
- Test: `pipeline/tests/test_place_corner_patterns.py`

**Interfaces:**
- Consumes: `Corners` (Task 1).
- Produces:
  - `@dataclass Spreads: pos_ft: float; dir_rad: float; miss: float; extra: float; stretch_log_scale: float;
    stretch_turn_rad: float; size: float` with `to_json() -> dict` and `@classmethod from_json(d) -> Spreads`.
  - `BASIS_PARTNERS = 4  # engineering: work limit`.
  - `bases(c: Corners) -> np.ndarray` (B, 2) int: each corner with its `BASIS_PARTNERS` nearest corners, both orders.
  - `pattern(c: Corners, base: tuple[int, int], size: float) -> np.ndarray` (n, 4): every other corner within
    `size * |base|` of the base's first corner, as (u, v, side0, side1) in the base's frame (origin the first corner,
    unit length and x axis the base). Page px are flipped to y-up before this, so both maps share handedness.
  - `match(scan: np.ndarray, scan_len: float, today: np.ndarray, today_len_ft: float, s: Spreads) -> tuple[float,
    np.ndarray]`: the log likelihood ratio and the (k, 2) index pairs of corners found.
  - `class CityIndex(today: Corners, s: Spreads)` with `posterior(scan: Corners, base: tuple[int, int]) ->
    tuple[np.ndarray, np.ndarray]` (today's base ids, chances; chances sum to at most 1, the rest is "nowhere").

- [ ] **Step 1: Write the failing tests**

```python
def test_pattern_is_scale_turn_free():  # a random corner set, and a copy scaled x3.7, turned 31 deg, shifted:
    # pattern() of the same base is equal to 1e-9
def test_match_finds_itself_and_rejects_mirror():  # match(p, p) > match(p, mirror of p) and > 0; mirror <= 0
def test_match_counts_misses_and_extras():  # drop one corner of today's pattern / add one stray scan corner:
    # the score falls by log of the miss / extra terms as Spreads says (exact to 1e-9)
def test_grid_place_has_low_chance_odd_place_high():  # synthetic city: a 30 x 30 grid of equal blocks plus one
    # diagonal street cutting six blocks; a perfect copy of a grid base gets posterior < 0.01 at its true base,
    # a base on the diagonal gets > 0.9
```

- [ ] **Step 2: Run them to make sure they fail** — Expected: FAIL (module missing).

- [ ] **Step 3: Implement `patterns.py`**

`match`: each of today's corners in the pattern is paired with at most one scan corner (nearest in (u, v), one to
one); a pair scores the Gaussian log density of its offset, `pos_ft / today_len_ft` as the sd in base units on both
axes, plus the two side directions' von Mises terms (`dir_rad`), against the uniform density over the pattern's disc;
unpaired today corners score `log(miss)`, unpaired scan corners `log(extra)`. Pairs farther than 4 sd are not
considered (`# engineering: search reach`). `CityIndex` hashes every today base's pattern corners by (u, v) cell of
side `2 * pos_ft / median base length`; `posterior` scores only bases sharing at least one cell with the scan
pattern, and normalises `exp(score)` over them plus `exp(0)` for "nowhere".

- [ ] **Step 4: Run the tests** — Expected: PASS.

- [ ] **Step 5: Commit** — message `place: corner patterns, the match chance and the city index`.

### Task 3: The spreads, measured on 2000 p08

**Files:**
- Create: `pipeline/src/sfzmaps/place/spreads.py`
- Modify: `pipeline/src/sfzmaps/cli.py` (command `place spreads`, beside `place_warped`)
- Test: `pipeline/tests/test_place_corner_spreads.py`

**Interfaces:**
- Consumes: `Corners`, `official_corners`, `scan_corners` (Task 1); `Spreads`, `pattern`, `bases` (Task 2).
- Produces: `measure(scan: Corners, refine: dict, today: Corners, size: float) -> Spreads`; file
  `data/place/corner-signal/spreads-<size>.json` (the Spreads, plus the sheet, the root and the commit it came from).

How each figure is measured, from the sheet's `refine.json` (inlier pairs) under the root given: `pos_ft` and
`dir_rad`, the spread of inlier offsets after fitting one similarity per pattern (so paper stretch is not counted);
`miss`, the share of today's corners inside the sheet's placed footprint with no inlier; `extra`, the share of scan
corners that are not inliers; `stretch_log_scale` and `stretch_turn_rad`, the spread over the sheet's patterns of
each pattern's own scale and turn about the sheet's.

- [ ] **Step 1: Write the failing test**

```python
def test_measure_recovers_drawn_spreads():  # synthetic: today's corners; a scan made from them with offsets drawn
    # at 3.0 ft sd, 20% dropped, 10% extras, local scale varying with sd 0.01; its refine dict of inliers;
    # measure(...) gives pos_ft within 10% of 3.0, miss within 0.03 of 0.20, extra within 0.03 of 0.10,
    # stretch_log_scale within 30% of 0.01
```

- [ ] **Step 2: Run it to make sure it fails** — Expected: FAIL.
- [ ] **Step 3: Implement `measure` and the command** `sfzmaps place spreads --root PATH --sheet SERIES/SHEET --size M`.
- [ ] **Step 4: Run the test** — Expected: PASS.
- [ ] **Step 5: Measure for real**, at sizes 2, 4 and 8:

```bash
cd pipeline
for m in 2 4 8; do uv run sfzmaps place spreads --root data/find/trial/all-pieces/finder \
  --sheet 2000-digital-zoning/2000-digital-zoning-p08 --size $m & done; wait
```
Expected: three files `data/place/corner-signal/spreads-{2,4,8}.json`, `pos_ft` a few feet.

- [ ] **Step 6: Commit** — the code and test only; message `place: the corner spreads, measured on a placed sheet`.

### Task 4: The signal map, shown to the owner

**Files:**
- Create: `pipeline/src/sfzmaps/place/signalmap.py`
- Modify: `pipeline/src/sfzmaps/cli.py` (command `place signal-map`)
- Test: `pipeline/tests/test_place_corner_signalmap.py`

**Interfaces:**
- Consumes: `official_corners`, `CityIndex.posterior`.
- Produces: `signal(today: Corners, idx: CityIndex) -> np.ndarray` (N,): per corner, the largest posterior at its own
  base over its bases (today's map scanned perfectly); `picture(blocks, today, sig, out: Path, outlines: dict[str,
  Polygon])`; files `data/place/corner-signal/signal-<size>.npz`, `signal-<size>.png`.

- [ ] **Step 1: Write the failing test** — `test_signal_low_on_grid_high_on_diagonal` on the Task 2 synthetic city.
- [ ] **Step 2: Run it to make sure it fails.**
- [ ] **Step 3: Implement.** The picture shades each of today's blocks by its corners' largest signal (one colour
  scale, legend), draws each of the 8 sheets' outline under today's placement thick and bright, labels them; under
  8,000 px a side. Today's placement is used for the outlines only, never as an input.
- [ ] **Step 4: Run the test** — Expected: PASS.
- [ ] **Step 5: Make the three maps** (`uv run sfzmaps place signal-map --size M` for 2, 4, 8, in parallel), print per
  sheet the sum of signal inside its outline.
- [ ] **Step 6: Commit** the code and test; message `place: the signal map of today's corners`.
- [ ] **Step 7: STOP. Send the owner the three pictures** (SendUserFile; caption: what is shaded, that it is today's
  map against itself, not a result) and the per-sheet sums. Wait for his go before Task 5.

### Task 5: The vote

**Files:**
- Create: `pipeline/src/sfzmaps/place/vote.py`
- Test: `pipeline/tests/test_place_corner_vote.py`

**Interfaces:**
- Consumes: Tasks 1-2.
- Produces:
  - `@dataclass Placement: transform: SheetTransform; pairs: np.ndarray` (k, 2) int (scan corner, today corner);
    `density: float; runner_up: float | None; votes: int; size: float`.
  - `place(scan: Corners, today: Corners, s: Spreads, page_shape: tuple[int, int]) -> Placement | None`.
  - `to_refine_result(p: Placement, scan: Corners, today_xy: np.ndarray) -> RefineResult` (labels as
    `refine.py`'s docstring defines them; `final_radius_ft` its default 15).
  - `PATTERN_SIZE = 4.0` (a stand-in until Task 7 sets the measured size) and `pattern_size() -> float`: the
    environment's `SFZMAPS_CORNER_SIZE` when set (Task 7's comparison only, logged), else `PATTERN_SIZE`.
  - `info(p: Placement | None) -> dict` (density, runner-up, their ratio, votes, control points, size) for the stage's
    record.

Each vote is (log scale, turn, x, y of the page centre in ft), from a similarity fitted to the found pairs of one
(scan base, today base) match, weighted by its posterior. Its 4 x 4 covariance is the fit's, plus the stretch spreads
carried out to the page centre (a vote d ft from the centre gets `d * stretch_log_scale` and `d * stretch_turn_rad`
added in position). Density at each vote: the weighted sum of Gaussian kernels of the others within 4 sd
(`cKDTree` over whitened votes). Winner: the vote of highest density. Runner-up: the highest density at a vote that is
a local maximum (no vote within 2 kernel sd is denser) and lies outside the winner's 4 sd. A vote belongs to the winner
when its kernel density at the winner exceeds the background density (votes spread uniformly over their observed
range). Their found pairs, one to one by summed weight, become GCPs (`source="auto"`), fitted with
`config.TPS_SMOOTHING`.

- [ ] **Step 1: Write the failing tests**, drawing every number from `spreads-4.json`'s measured values (copied into
  the test as constants with their source named):

```python
def test_places_a_turned_scaled_crop():  # synthetic city of Task 2 + three odd places; a scan = a crop holding two
    # of them, scaled to 4.7 ft/px, turned 2 deg, with drawn offsets, misses and extras: the placement's page
    # centre lands within one street width (66 ft) of the truth, scale within 1%, turn within 0.2 deg
def test_all_grid_crop_reports_near_tie():  # a crop of the even grid only: runner_up / density > 0.5
def test_too_few_corners_is_none():  # 2 scan corners -> place(...) is None
def test_refine_result_labels():  # to_refine_result: the pairs are "inlier"; a corner 10 ft from a today corner
    # under the transform is "outlier"; one 100 ft from any is "no_equivalent", dist_ft inf-free
```

- [ ] **Step 2: Run them to make sure they fail** — Expected: FAIL.
- [ ] **Step 3: Implement `vote.py`.**
- [ ] **Step 4: Run the tests** — Expected: PASS.
- [ ] **Step 5: Commit** — message `place: the corner vote, all at once`.

### Task 6: `--placer corners` in the run

**Files:**
- Modify: `pipeline/src/sfzmaps/runner.py` (`run_sheet`, `run_series`, `STAGES`), `pipeline/src/sfzmaps/cli.py`
  (`run`: option `--placer`, `labels` or `corners`, default `labels`)
- Test: `pipeline/tests/test_runner.py`

**Interfaces:**
- Consumes: `scan_corners`, `official_corners`, `place`, `to_refine_result`, `info`, `pattern_size` (Tasks 1, 5); `Spreads.from_json`.
- Produces: `run_sheet(..., placer: Literal["labels", "corners"] = "labels")`; `run_series(..., placer=...)`;
  `STAGES` gains `"corners"` (accepted by `--until`).

With `placer="corners"` the `rough` and `refine` stages do not run; one stage `corners` writes `refine_raw.json`
(`_result_json(to_refine_result(...))` plus `"corners": info(...)`), its inputs `blocks_px.geojson`,
`data/place/corner-signal/spreads-<pattern_size()>.json` and `_ref_inputs()`. `place()` returning `None` writes no transform and the score step records
`insufficient_anchors`, as a sheet with no rough fit does today. `rough.json` is deleted if present (no stale start
beside a corners placement).

- [ ] **Step 1: Write the failing tests**

```python
def test_corners_placer_skips_rough_and_refine(tmp_path, monkeypatch):  # a fake page whose blocks file and ref
    # are tiny synthetic ones (Task 5's crop): run_sheet(placer="corners", until="changes") writes refine_raw.json
    # with a "corners" record and refine.json; rough.json absent; anchors.rough_fit never called (monkeypatched to raise)
def test_corners_placer_none_scores_insufficient(tmp_path, monkeypatch):  # 2 corners: score reason
    # "insufficient_anchors", no transform.json
```

- [ ] **Step 2: Run them to make sure they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest tests/test_runner.py -v` — Expected: all PASS, the existing ones untouched.
- [ ] **Step 5: Commit** — message `run: --placer corners, the corner vote in place of rough and refine`.

### Task 7: Pattern size, chosen on p08

- [ ] **Step 1: Make the root** for the 8 sheets (all sheets in one call):

```bash
cd pipeline
S="--sheet 1921/20180102094142210 --sheet 1921/20180102094149543 --sheet 1921/20180102094348509 \
   --sheet 1921/20180102100525362 --sheet 1960/1 --sheet 1960/7 \
   --sheet 2000-digital-zoning/2000-digital-zoning-p07 --sheet 2000-digital-zoning/2000-digital-zoning-p08"
uv run sfzmaps find trial root --trial corner-signal --arm finder $S
uv run sfzmaps find blocks --run all-pieces --trial corner-signal $S
R=data/find/trial/corner-signal/finder
for x in 1921 1960 2000-digital-zoning; do mkdir -p $R/frame && /bin/cp -cR data/frame/$x $R/frame/; done
mkdir -p $R/place/corner-signal && /bin/cp -c data/place/corner-signal/spreads-*.json $R/place/corner-signal/
```
Expected: each sheet's `work/.../blocks_px.geojson` is the finder's (the command prints it); `frame/` copied, not
linked.

- [ ] **Step 2: Run p08 at each size** (one copy of the root per size, `cp -cR`, so the runs don't share files), in
  parallel: `SFZMAPS_DATA_DIR=<root-m> SFZMAPS_MAX_USD=0 SFZMAPS_CORNER_SIZE=<m> uv run sfzmaps run --year
  2000-digital-zoning --sheet 2000-digital-zoning-p08 --placer corners --until score`. 
- [ ] **Step 3: Choose.** Right = the placement's page centre within one street width of today's placement and turn
  within 0.5 deg (today's placement is the check on this training sheet only). Of the right ones, the widest
  density / runner-up ratio. Set `PATTERN_SIZE` with a comment naming this measurement; commit with the numbers in the
  message.

### Task 8: The 8 sheets, scored and pictured

- [ ] **Step 1: Place all 8**, one process per sheet, in parallel, in the root of Task 7 Step 1:

```bash
cd pipeline; R=$PWD/data/find/trial/corner-signal/finder
for s in 1921/20180102094142210 1921/20180102094149543 1921/20180102094348509 1921/20180102100525362 \
         1960/1 1960/7 2000-digital-zoning/2000-digital-zoning-p07 2000-digital-zoning/2000-digital-zoning-p08; do
  SFZMAPS_DATA_DIR=$R SFZMAPS_MAX_USD=0 uv run sfzmaps run --year ${s%/*} --sheet ${s#*/} --placer corners &
done; wait
```

- [ ] **Step 2: Warp** each series, in parallel: `SFZMAPS_DATA_DIR=$R SFZMAPS_WARP_DEVICE=cpu uv run sfzmaps warp
  <series>` for 1921, 1960, 2000-digital-zoning.
- [ ] **Step 3: Score and picture**, per series in parallel: `SFZMAPS_DATA_DIR=$R uv run sfzmaps place measure
  <series> <sheets>` and `SFZMAPS_DATA_DIR=$R uv run sfzmaps place warped <series> <sheets> --placement today`.
- [ ] **Step 4: Look** at every warped picture (whole sheet, then the worst and the busiest places) before writing
  anything about it.
- [ ] **Step 5: Write `docs/research/corner-signal-placement-2026-11-25.md`**: per sheet, placed or not by the
  pipeline's check; street-cut median and 90th percentile in ft with the sides measured; density / runner-up;
  control points; what the picture shows. p08 marked as the training sheet. No old-placement numbers. Commit it.
- [ ] **Step 6: Send the owner** the table (short) and the warped pictures (SendUserFile, each captioned as a result
  and with what to look at). Update the placement handoff memory.
