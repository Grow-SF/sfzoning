# Sheets Agree (tiling pick + seam ties) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Place every sheet of a series so that the sheets tile the city. Then make neighbouring sheets agree on the crossings they both drew. Run it on 1921 and record the results.

**Architecture:**
- `agree.py` picks one of each sheet's step 3 candidates. Each candidate is scored by evidence x share of map area that no other sheet covers x how well its scale fits the series. Each sheet in turn takes its best candidate until no pick changes.
- `seams.py` finds the crossings that two overlapping sheets both drew. It places each at the inverse-variance mean of the sheets' estimates, and adds it as a control point to every sheet that did not match it to today's map.
- `agree_series.py` runs both parts on a series and writes `placed_tiled/` (Part 1) and `placed_agree/` (Parts 1 and 2). `stitch.py` and `tiling.py` read `placed_agree/` first.

**Tech Stack:** Python, numpy, scipy (cKDTree), shapely 2, rasterio.features, cv2, `sfzmaps.transform.SheetTransform` / `GCP`, and the spike's `eigen`, `geom`, `run_series`, `sheetdata` modules.

**Spec:** `docs/superpowers/specs/2026-11-27-sheets-agree-design.md`

## Global Constraints

- Work in `/Users/sbuss/workspace/sfzoning/.claude/worktrees/placement-one-process/pipeline`, branch `placement-one-process`. Commits stay local and are never pushed.
- Run every command from `pipeline/`, one plain command at a time.
- Python: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python <script>`.
- Tests: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python -m pytest scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py -q`. Run only this file; never the full suite.
- Cost: $0. No paid API calls, no GPL-family dependencies, no change to `pipeline/src/` or `pipeline/inputs/`.
- Before every commit, `pgrep -fl "sfzmaps build"` must print nothing. Every commit message ends with these two lines:
  ```
  Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM
  ```
- Never commit anything under `pipeline/data/`.
- No hand-picked cut-offs, caps or windows in the method.
  - The only fixed numbers are the ones the spec lists: SIMPLIFY_PX = 2, MAX_PASSES = 50, EM stop 1e-9 / 200 rounds, the seam picture's 500 ft margin, and existing constants.
  - Mark each in code with a comment: `# engineering: ...` or `# display only`.
- Files new to the spike start with a docstring that says what the file does and why, in the style of the existing spike files.
- If a check in Task 5 fails, stop and report the numbers. Do not tune anything.

## Review Focus

1. **A sheet whose every candidate lies wholly on other sheets' ground.** Every value is -inf, so the sheet keeps its current pick and the loop still ends. Tested in Task 1 (`test_sheet_wholly_on_other_ground_keeps_its_pick`).
2. **A series with fewer than three placed sheets, or other picks all at one G.** There is no measurable spread, so the scale term must be 1, not a division by zero. Tested in Task 1 (`test_no_scale_evidence_without_two_other_sheets_and_no_ground_without_area`).
3. **A scale far from the series underflowing to 0.** The scale term must be computed in log space, so that a candidate's value never becomes NaN and the comparison between candidates still works. Tested in Task 1 (`test_scale_far_from_the_series_loses_to_a_weaker_candidate`).
4. **A crossing shared by three sheets (corner overlaps).** The crossing gets one control point at the mean of its ties' targets, never two control points at one page px. Tested in Task 2 (`test_a_crossing_tied_to_two_sheets_gets_one_control_point`).
5. **Sheets whose kept areas do not overlap, or that have fewer than two crossings in the overlap.** Such a pair gets no ties and nothing crashes. Tested in Task 2 (`test_no_ties_between_sheets_that_do_not_overlap`).

---

## File Structure

All paths are under `pipeline/scripts/spikes/street-fingerprint-2026-11-27/`.

- Create `agree.py`, Part 1 (pure, no file IO except `kept_outline`'s input array):
  - the candidate record and footprints
  - new-ground share
  - the scale mixture
  - the joint pick
- Create `seams.py`, Part 2 (pure):
  - the shared-crossing match
  - tie targets
  - refit with ties
  - seam distances
- Create `agree_series.py`, the runner. It places a series, runs Parts 1 and 2, writes `placed_tiled/`, `placed_agree/` and `agree/<series>_agree.json`, and prints the checks.
- Modify `stitch.py`:
  - a `KINDS` order with `placed_agree` first
  - `--kinds` / `--tag` options
  - a sidecar JSON with the picture's map frame
- Modify `tiling.py`: `placed_transform` uses `stitch.KINDS`.
- Create `seam_look.py`: one sheet pair's shared crossings drawn before and after on crops of the stitched pictures.
- Modify `test_fingerprint.py`: add the tests of Tasks 1 and 2.
- Modify `docs/superpowers/specs/2026-11-27-sheets-agree-design.md`: Task 5 fills in its Results section.

---

### Task 1: Part 1, pick each sheet's candidate so the series tiles the city (`agree.py`)

**Files:**
- Create: `pipeline/scripts/spikes/street-fingerprint-2026-11-27/agree.py`
- Test: `pipeline/scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py` (append)
- Also commit the spec and this plan: `docs/superpowers/specs/2026-11-27-sheets-agree-design.md`, `docs/superpowers/plans/2026-11-27-sheets-agree.md`

**Interfaces:**
- Consumes: `geom.apply(s, th, t, P)` (scan coordinates have y up: page (x, row) -> scan (x, -row)).
- Produces, used by Task 3:

```python
SIMPLIFY_PX = 2.0          # engineering: outline wiggle below this is dropped (area changes < 0.1%)
MAX_PASSES = 50            # engineering: stops a pick loop that never settles (1921 settles in 2)
EM_ROUNDS, EM_TOL = 200, 1e-9   # engineering: stop for the EM of the scale mixture's share

@dataclass
class Cand:
    evidence: float            # sqrt(2 x step 3 score)
    foot: shapely.Geometry     # the kept area on the map (ft), carried by the candidate's similarity
    log_g: float               # log of the ground (ft) the kept area's short side covers under this candidate

def evidence(score: float) -> float                                  # sqrt(2 * score)
def kept_outline(mask: np.ndarray) -> shapely.Geometry               # page px (x, row); mask True = kept
def short_side_px(kept: shapely.Geometry) -> float                   # short side of its minimum rotated rectangle
def footprint(kept: shapely.Geometry, pl: tuple) -> shapely.Geometry # world ft: geom.apply(*pl, xy * [1, -1])
def new_share(foot: shapely.Geometry, others: list) -> float         # 1 - area(foot ∩ union(others)) / area(foot); 0.0 for zero area
def scale_fit(cands: dict[str, list[Cand]], pick: dict[str, int]) -> tuple[dict[str, list[float]], float]
    # (w[sheet][k] = probability candidate k's G is the series', pi) = exp of _log_scale_fit's log w
def _log_scale_fit(cands: dict[str, list[Cand]], pick: dict[str, int]) -> tuple[dict[str, list[float]], float]
    # (log w, pi), computed in log space (pick_sheets uses this, so a far scale never becomes log(0))
def pick_sheets(cands: dict[str, list[Cand]], start: dict[str, int] | None = None
                ) -> tuple[dict[str, int], int | None, dict]
    # (pick, passes used or None when MAX_PASSES ran out, info = {"w", "pi", "log_values", "shares"})
```

- [ ] **Step 1: Write the failing tests** (append to `test_fingerprint.py`; add `import pytest`, `import shapely`, `import agree` beside the existing imports)

```python
def _cand(ev, box, g_ft):
    return agree.Cand(ev, shapely.box(*box), math.log(g_ft))


# Numbers measured on 1921 (spec, "What was measured"): a kept area covers about 9,850 x 13,000 ft; the right picks'
# G is 9,638-10,050 ft; Bayview's step 3 pick has evidence sqrt(2 x 13,696) = 165.5 and lies 69% over its neighbours,
# its right candidate sqrt(2 x 5,574) = 105.6 and 27-29%.
_FAR = [10026.0, 9892.0, 9846.0, 9738.0]            # right picks' G of four sheets elsewhere


def _series(c_cands):
    s = {"A": [_cand(246.0, (0, 0, 9850, 13000), 9866.0)],
         "B": [_cand(566.0, (6700, 0, 16550, 13000), 9877.0)],
         "C": c_cands}
    for k, g in enumerate(_FAR):                     # far off: no overlap, they give the scale's spread
        s[f"F{k}"] = [_cand(300.0, (60000 + 20000 * k, 60000, 69850 + 20000 * k, 73000), g)]
    return s


def test_pick_moves_a_sheet_off_its_neighbours_ground():
    over = _cand(165.5, (3000, -4000, 12850, 9000), 9816.0)      # step 3's pick: lies over A and B
    own = _cand(105.6, (3000, -9500, 12850, 3500), 9783.0)       # on its own ground
    s = _series([over, own])
    ab = [s["A"][0].foot, s["B"][0].foot]
    assert agree.new_share(over.foot, ab) == pytest.approx(4000 / 13000, abs=1e-6)
    assert agree.new_share(own.foot, ab) == pytest.approx(9500 / 13000, abs=1e-6)
    pick, passes, _ = agree.pick_sheets(s)
    assert pick["C"] == 1 and passes is not None
    assert all(pick[k] == 0 for k in s if k != "C")
    again, _, _ = agree.pick_sheets(s, start={**{k: 0 for k in s}, "C": 1})
    assert again == pick


def test_scale_far_from_the_series_loses_to_a_weaker_candidate():
    g = 9912.0                                                    # Lake Merced's right G
    big = _cand(165.5, (3000, -30000, 12850, -17000), 2.19 * g)   # 11.343 / 5.175 ft per px: the wrong scale seen
    right = _cand(105.6, (3000, -30000, 12850, -17000), g)        # same ground: only the scale differs
    pick, _, info = agree.pick_sheets(_series([big, right]))
    assert pick["C"] == 1
    assert info["w"]["C"][0] < 1e-6 < 0.5 < info["w"]["C"][1]
    assert all(np.isfinite(v) for v in info["log_values"]["C"])


def test_no_scale_evidence_without_two_other_sheets_and_no_ground_without_area():
    s = {"A": [_cand(246.0, (0, 0, 9850, 13000), 9866.0)],
         "B": [_cand(165.5, (0, 0, 9850, 13000), 21700.0), _cand(105.6, (20000, 0, 29850, 13000), 9783.0)]}
    w, _ = agree.scale_fit(s, {"A": 0, "B": 0})
    assert w == {"A": [1.0], "B": [1.0, 1.0]}
    assert agree.new_share(shapely.Polygon(), [s["A"][0].foot]) == 0.0
    pick, _, _ = agree.pick_sheets(s)
    assert pick["B"] == 1                                          # candidate 0 lies wholly on A's ground


def test_sheet_wholly_on_other_ground_keeps_its_pick():
    s = _series([_cand(165.5, (0, 0, 9850, 13000), 9816.0), _cand(105.6, (6700, 0, 16550, 13000), 9783.0)])
    pick, passes, _ = agree.pick_sheets(s)
    assert pick["C"] == 0 and passes is not None
```

- [ ] **Step 2: Run the tests to check they fail**

Run: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python -m pytest scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py -q`
Expected: collection error `ModuleNotFoundError: No module named 'agree'`.

- [ ] **Step 3: Implement `agree.py` with the interfaces above**

Header: `sys.path.insert(0, str(Path(__file__).parent))`, then `import sheetdata  # noqa: E402` (it puts the earlier spike's folder on the path), then `import geom`.

- `kept_outline`: `rasterio.features.shapes(mask.astype(np.uint8), mask=mask)`, keep the value-1 shapes, `shapely.union_all`, `.simplify(SIMPLIFY_PX)`.
- `short_side_px`: the shorter side of `shapely.minimum_rotated_rectangle(kept)`.
- `footprint`: `shapely.transform(kept, lambda xy: geom.apply(s, th, t, xy * [1, -1]))`.

`_log_scale_fit` works in log space (`scale_fit` returns its `exp`):

```
if the range of log_g over every candidate of every sheet is 0: every w = 1.0
for each sheet s: v = [log_g of the other sheets' current picks]
    if len(v) < 2 or SD(v, ddof=1) == 0: s has no scale evidence (its w = 1.0)
    else mu_s, sd_s = mean(v), SD(v, ddof=1)
U = 1 / (max - min of log_g over every candidate of every sheet)
log g_k = Gaussian log-density of log_g_k under (mu_s, sd_s)
pi: start 0.5; repeat (EM_ROUNDS at most, stop when |change| < EM_TOL):
    r_k = exp(log(pi) + log g_k - logaddexp(log(pi) + log g_k, log(1 - pi) + log U))
    pi = mean of r_k over the candidates of every sheet that has scale evidence
log w_k = log r_k at the final pi        (sheets without scale evidence: 0.0)
```

`pick_sheets`:

```
pick = start or {s: 0 for s in cands}     # 0 = step 3's own pick (candidates in step 3's order)
for passes in 1..MAX_PASSES:
    log_w, pi = _log_scale_fit(cands, pick)
    changed = False
    for s in sorted(cands):
        others = [cands[t][pick[t]].foot for t in cands if t != s]
        log_value_k = log(evidence_k) + log(new_share_k) + log_w_k     # log(0) of a share = -inf, no warning
        if every log_value is -inf: keep pick[s]
        else best = first index of the maximum; if best != pick[s]: pick[s] = best; changed = True
    if not changed: return pick, passes, info (w, pi, log_values and shares against the final picks)
return pick, None, info
```

`info["w"]` holds probabilities, `exp(log w)`; underflow to 0.0 there is fine. The values always use `log w`.

- [ ] **Step 4: Run the tests to check they pass**

Run: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python -m pytest scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py -q`
Expected: `7 passed`.

- [ ] **Step 5: Commit**

```bash
pgrep -fl "sfzmaps build"
git add scripts/spikes/street-fingerprint-2026-11-27/agree.py scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py ../docs/superpowers/specs/2026-11-27-sheets-agree-design.md ../docs/superpowers/plans/2026-11-27-sheets-agree.md
git commit -m "spike: pick each sheet's placement so the series tiles the city (area, scale, step 3 evidence)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM"
```

---

### Task 2: Part 2, crossings both sheets drew become tie points (`seams.py`)

**Files:**
- Create: `pipeline/scripts/spikes/street-fingerprint-2026-11-27/seams.py`
- Test: `pipeline/scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py` (append)

**Interfaces:**
- Consumes: `eigen.match(scan, pl, map_xy, map_tree, cvec) -> {"pairs": [(i, a)], ...}`, `sfzmaps.transform.GCP`, `SheetTransform`, `sfzmaps.config.TPS_SMOOTHING`.
  - `cvec(r)` returns arrays `(core, broad, broad_share)` for distances `r` (ft).
- Produces, used by Task 3:

```python
@dataclass
class Sheet:
    page: np.ndarray           # (n, 2) scan crossings, page px (x, row)
    T: SheetTransform          # its Part 1 placement
    foot: shapely.Geometry     # its kept area on the map (ft), Part 1's footprint
    today: dict[int, int]      # scan crossing -> index into today_xy of today's crossing it matched (step 3's pairs)
    ft_per_px: float

@dataclass
class Tie:
    a: str
    i: int
    b: str
    j: int
    kind: str                  # "same today" | "different today" | "one today" | "neither"
    target: np.ndarray         # (2,) world ft

def shared_crossings(Wa: np.ndarray, Wb: np.ndarray, overlap: shapely.Geometry, cvec) -> list[tuple[int, int]]
    # (i, j) indices into Wa, Wb (world ft): the crossings inside `overlap` matched by eigen.match with the
    # identity placement (1.0, 0.0, np.zeros(2)); [] when either side has fewer than 2 inside
def spread_at(sheet: Sheet, i: int, cvec) -> float
    # core(r) at r = ft from crossing i to the sheet's nearest control point (page px distance x ft_per_px)
def ties(sheets: dict[str, Sheet], today_xy: np.ndarray, cvec) -> list[Tie]
def with_ties(sheets: dict[str, Sheet], ties: list[Tie]) -> dict[str, SheetTransform]
def apart(T: dict[str, SheetTransform], sheets: dict[str, Sheet], ties: list[Tie]) -> np.ndarray
    # per tie: ft between T[a] of a's crossing i and T[b] of b's crossing j
```

Rules for `ties` (spec, Part 2):

- Take every pair `a < b` (sorted names) whose `foot`s overlap with area > 0. Then `W = sheet.T.to_world(sheet.page)` for each, and `shared_crossings` inside the overlap.
- Kind:
  - "same today": both sheets matched the crossing to the same today index.
  - "different today": both matched it, to different indices.
  - "one today": one sheet matched it.
  - "neither": no sheet matched it.
- The estimate from each sheet:
  - Matched: `(today_xy[today[i]], core0)`, where `core0 = float(cvec(np.zeros(1))[0][0])`.
  - Unmatched: `(W[i], spread_at(sheet, i, cvec))`.
- `target` = the mean of the estimates, weighted by 1 / spread².

Rules for `with_ties`:

- For each sheet in `sheets`, collect the tie ends that are its own (`a`, `i`) or (`b`, `j`) and whose crossing is not in `sheet.today`. Skip ends whose sheet is not in `sheets`.
- Group them by crossing. Add one `GCP(px, py, wx, wy, "auto")` per crossing, at the mean of its targets.
- Refit with `SheetTransform(list(sheet.T.gcps) + new, config.TPS_SMOOTHING)`. A sheet with nothing new keeps `sheet.T`.

- [ ] **Step 1: Write the failing tests** (append; add `import seams`, `import shapely.affinity`, `from sfzmaps import config`, `from sfzmaps.transform import GCP, SheetTransform`)

```python
def _cvec(r):
    """The allowance table's first cell (measured): core 10.2 ft, broad 30.6 ft."""
    n = len(np.atleast_1d(r))
    return np.full(n, 10.2), np.full(n, 30.6), np.full(n, 0.2)


def test_shared_crossings_pair_the_same_printed_crossing():
    rng = np.random.default_rng(21)
    city = _synthetic_city()
    lo = city.min(0)
    strip = city[(city[:, 0] > lo[0] + 2000) & (city[:, 0] < lo[0] + 3200)]
    ia = np.flatnonzero(rng.random(len(strip)) > 0.35)            # the finder misses 35% (as in _sheet)
    ib = np.flatnonzero(rng.random(len(strip)) > 0.35)
    Wa = strip[ia] + rng.normal(0, 10.2, (len(ia), 2))             # core of a well drawn crossing
    Wb = strip[ib] + [30.0, 0.0] + rng.normal(0, 10.2, (len(ib), 2))   # 1921 "neither" ties: 30 ft apart (median)
    overlap = shapely.box(lo[0] + 1900, lo[1] - 100, lo[0] + 3300, city[:, 1].max() + 100)
    pairs = seams.shared_crossings(Wa, Wb, overlap, _cvec)
    common = len(np.intersect1d(ia, ib))
    right = sum(ia[i] == ib[j] for i, j in pairs)
    assert right >= 0.9 * common
    assert len(pairs) - right <= 0.1 * common


def _seam_pair():
    """Two sheets at 5 ft per px over a 400 ft grid. a is pinned by today's crossings west of x = 1,600 ft, b east
    of 2,400; both draw the strip between, where today's map has nothing, and b draws it 30 ft east (the measured
    median gap of such crossings on 1921)."""
    O = np.array([6.0e6, 2.1e6])
    grid = np.array([(x, y) for x in np.arange(0, 4001, 400.0) for y in np.arange(0, 4001, 400.0)]) + O
    out = {}
    for name, x0, sel, pinned in (("a", 0.0, lambda x: x <= 2400, lambda x: x < 1600),
                                  ("b", 1600.0, lambda x: x >= 1600, lambda x: x > 2400)):
        idx = np.flatnonzero(sel(grid[:, 0] - O[0]))
        x = grid[idx, 0] - O[0]
        pin = pinned(x)
        east = np.where(~pin, 30.0, 0.0) if name == "b" else np.zeros(len(idx))
        page = np.c_[(x - x0 + east) / 5.0, (O[1] + 4000 - grid[idx, 1]) / 5.0]
        T = SheetTransform([GCP(*page[k], *grid[idx[k]], "auto") for k in np.flatnonzero(pin)],
                           config.TPS_SMOOTHING)
        foot = shapely.box(O[0] + x0 - 200, O[1] - 200, O[0] + x0 + 2600, O[1] + 4200)
        out[name] = seams.Sheet(page=page, T=T, foot=foot,
                                today={int(k): int(idx[k]) for k in np.flatnonzero(pin)}, ft_per_px=5.0)
    return out, grid


def test_ties_close_the_seam_and_leave_pinned_crossings():
    sheets, grid = _seam_pair()
    ties = seams.ties(sheets, grid, _cvec)
    assert len(ties) == 33 and all(t.kind == "neither" for t in ties)
    before = seams.apart({k: s.T for k, s in sheets.items()}, sheets, ties)
    T2 = seams.with_ties(sheets, ties)
    after = seams.apart(T2, sheets, ties)
    assert np.median(after) < 0.2 * np.median(before)               # plan-scratch m7: 30.0 -> 2.5 ft
    for k, s in sheets.items():
        pins = np.array([[g.px, g.py] for g in s.T.gcps])
        moved = np.hypot(*(T2[k].to_world(pins) - s.T.to_world(pins)).T)
        assert np.median(moved) < 1.0                                # m7: 0.35 ft


def test_a_crossing_tied_to_two_sheets_gets_one_control_point():
    sheets, _ = _seam_pair()
    a = sheets["a"]
    assert 50 not in a.today                                         # a strip crossing (x = 1,600 ft)
    t1 = seams.Tie("a", 50, "b", 0, "neither", np.array([6.0e6 + 2000.0, 2.1e6 + 2000.0]))
    t2 = seams.Tie("a", 50, "c", 0, "neither", np.array([6.0e6 + 2010.0, 2.1e6 + 2004.0]))
    T2 = seams.with_ties({"a": a}, [t1, t2])
    new = T2["a"].gcps[len(a.T.gcps):]
    assert len(new) == 1
    assert (new[0].wx, new[0].wy) == pytest.approx((6.0e6 + 2005.0, 2.1e6 + 2002.0))
    assert (new[0].px, new[0].py) == pytest.approx(tuple(a.page[50]))


def test_no_ties_between_sheets_that_do_not_overlap():
    sheets, grid = _seam_pair()
    sheets["b"].foot = shapely.affinity.translate(sheets["b"].foot, 50000.0, 0.0)
    assert seams.ties(sheets, grid, _cvec) == []
```

- [ ] **Step 2: Run the tests to check they fail**

Run: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python -m pytest scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py -q`
Expected: collection error `ModuleNotFoundError: No module named 'seams'`.

- [ ] **Step 3: Implement `seams.py` with the interfaces and rules above**

- Points inside an overlap: `shapely.contains_xy(overlap, W[:, 0], W[:, 1])`.
- Nearest control point: the distance from `sheet.page[i]` to the `(px, py)` of `sheet.T.gcps`.
- The module docstring states:
  - the print decides where a shared crossing goes;
  - today's crossing enters only as one weighted estimate;
  - areas already pinned stay put through the weights.

- [ ] **Step 4: Run the tests to check they pass**

Run: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python -m pytest scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py -q`
Expected: `11 passed`.

- [ ] **Step 5: Commit**

```bash
pgrep -fl "sfzmaps build"
git add scripts/spikes/street-fingerprint-2026-11-27/seams.py scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py
git commit -m "spike: crossings two sheets both drew become tie points (inverse-variance target)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM"
```

---

### Task 3: The series runner (`agree_series.py`), run on 1921

**Files:**
- Create: `pipeline/scripts/spikes/street-fingerprint-2026-11-27/agree_series.py`

**Interfaces:**
- Consumes:
  - Task 1: `agree.Cand`, `evidence`, `kept_outline`, `short_side_px`, `footprint`, `pick_sheets`.
  - Task 2: `seams.Sheet`, `ties`, `with_ties`, `apart`.
  - `run_series.sheets_of(series) -> (list[sid], skipped)` and `run_series.place(sid, city, city_tree, nums, cvec, tol, zone) -> rec`. `rec["_spikes"]` is every fitted candidate, best score first, each with `pl`, `pairs`, `score`. `rec` has no `_spikes` when the sheet is not placed.
  - `sheetdata.city()`, `sheetdata.scan(sid)`, `sheetdata.OUT`, `sheetdata.PIPE`; `sfzmaps.place.inputs.frame_cut(series, sheet)`; `runner._transform_json(T, "auto")`.
  - Set-up as in `repick.main`: `nums`, `cvec`, `core`, `tol`, `zone`, and `spectrum.MAX_SIDE = run_series.SIDE`.
- Produces, used by Tasks 4 and 5:
  - `data/place/street-fingerprint/placed_tiled/<series>/<sheet>/transform.json` (Part 1)
  - `data/place/street-fingerprint/placed_agree/<series>/<sheet>/transform.json` (Parts 1 and 2)
  - `data/place/street-fingerprint/agree/<series>_agree.json`:
    ```
    {"passes", "pi",
     "sheets": {sid: {"pick", "candidates", "value_table": [[log_value, evidence, new_share, w, centre_ft_or_null], ...],
                      "centre_tiled_ft", "centre_agree_ft", "ties_added", "lines_reused",
                      "control_residual_ft": {"before": [median, max], "after": [median, max]}}},
     "ties": [{"a", "i", "b", "j", "kind", "target", "wa_before", "wb_before", "wa_after", "wb_after",
               "before_ft", "after_ft"}],
     "by_kind": {kind: {"n", "before": [median, p90, max], "after": [median, p90, max]}},
     "by_pair": {"a|b": {"n", "neither", "before_median", "after_median"}}}
    ```
    - In `value_table`, `centre_ft_or_null` is the candidate's similarity page centre against today's placement, for the check only.

Functions:

```python
CANDIDATES = 3   # existing need: Lake Merced is right only with 3 step 1 candidates (sets run_series.CANDIDATES)

def candidates_of(sid: str, rec: dict) -> tuple[list[agree.Cand], list[dict]]
    # the spikes with >= 4 pairs, in step 3's order, and their Cands (footprint and G from inputs.frame_cut)
def base_transform(sid: str, spike: dict, rank: int, city: dict) -> tuple[SheetTransform, bool]
    # (Part 1 placement, lines_reused): placed_lines/<sid>/transform.json when rank == 0, that file exists, and
    # placed/<sid>/result.json's "score" == spike["score"] (math.isclose, rel_tol=1e-12: the same candidate
    # lines.py ran from); otherwise a TPS (config.TPS_SMOOTHING) through the spike's pairs, as run_series.place builds it
def centre_vs_today(sid: str, T: SheetTransform) -> float | None
    # check only: page centre (w/2, h/2 of sheetdata.scan) against data/warp/<sid>/transform.json; None without one
def main(series: str, write: bool) -> None
    # usage: agree_series.py SERIES [--no-write]
```

What `main` prints:

- One line per sheet: `<sid> picks candidate <k+1> of <n> (step 3: 1) | value <exp(log_value):.1f> (evidence <e:.0f>, new ground <100*share:.0f>%, scale fit <w:.2f>) | next best <v2:.1f> (candidate <m+1>, <its centre:.0f> ft from today's) | centre <d:.0f> ft from today's | lines reused: yes/no`.
- `passes <n>, pi <pi:.2f>`.
- One line per tie kind: `<kind>: <n> shared crossings, apart before median <..:.1f> / p90 <..:.1f> / max <..:.1f> ft, after <..> / <..> / <..> ft`.
- One line per sheet pair, most "neither" ties first.
- One line per sheet: `+<n> tie points | control points from their targets: median <..:.2f> -> <..:.2f>, max <..:.1f> -> <..:.1f> ft | centre <..:.0f> -> <..:.0f> ft from today's`.

Sheets with no candidates are printed as `<sid>: no candidate, left out`.

- [ ] **Step 1: Implement `agree_series.py` as specified**

Part 2 inputs per sheet:
- `today = dict(spike["pairs"])`
- `page = sheetdata.scan(sid)["xy"] * [1, -1]`
- `foot` = the pick's footprint
- `ft_per_px = T.median_scale_ft_per_px((h, w))`

Control residuals use every GCP of the Part 1 transform: the distance between `T.to_world([px, py])` and `(wx, wy)`, before (Part 1) and after (Part 2).

With `--no-write`, nothing is written under `data/`.

- [ ] **Step 2: Run it on 1921 without writing**

Run: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python scripts/spikes/street-fingerprint-2026-11-27/agree_series.py 1921 --no-write`

Expected (from the measurements in `data/place/street-fingerprint/plan-scratch/`, m4-m8):

- `passes 2`, pi about 0.29.
- Every sheet picks `candidate 1`, except 1921/20180102094325427 (Bayview), which picks `candidate 4`. Bayview's value is about 70 against about 53 for the next best, and its centre is about 40 ft from today's.
- Lake Merced (1921/20180102094355582) shows `lines reused: yes` and centre 68.7 ft.
- Each sheet that keeps candidate 1 has a centre distance equal to `centre_vs_today_ft` in its `data/place/street-fingerprint/placed/1921/<sheet>/result.json` (rounded): 14, 3, 6, 10, 4, 33, 6, 1, 7, 11, 13, 2.
- Kinds: about 1,250 shared crossings over about 24 pairs. "neither": about 230, before median about 30 ft. "one today": about 60, before median about 49 ft. In both, the median after is lower than before.

If the picks differ from this, stop and report the printed table. Do not tune anything.

- [ ] **Step 3: Run it with writing**

Run: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python scripts/spikes/street-fingerprint-2026-11-27/agree_series.py 1921`
Expected: the same printout. `ls data/place/street-fingerprint/placed_agree/1921` lists 14 sheets, and `data/place/street-fingerprint/agree/1921_agree.json` exists.

- [ ] **Step 4: Commit**

```bash
pgrep -fl "sfzmaps build"
git add scripts/spikes/street-fingerprint-2026-11-27/agree_series.py
git commit -m "spike: run the tiling pick and the seam ties over a series

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM"
```

---

### Task 4: Stitch reads the new placements; seam picture

**Files:**
- Modify: `pipeline/scripts/spikes/street-fingerprint-2026-11-27/stitch.py` (the `for kind in ("placed_lines", "placed")` loop in `main`, the output names, `__main__`)
- Modify: `pipeline/scripts/spikes/street-fingerprint-2026-11-27/tiling.py` (`placed_transform`)
- Create: `pipeline/scripts/spikes/street-fingerprint-2026-11-27/seam_look.py`

**Interfaces:**
- Consumes: the Task 3 outputs (`placed_tiled/`, `placed_agree/`, `agree/<series>_agree.json` and its `ties` entries with `wa_before`, `wb_before`, `wa_after`, `wb_after`).
- Produces:

```python
# stitch.py
KINDS = ("placed_agree", "placed_lines", "placed")
def main(series: str, ft: float, kinds: tuple = KINDS, tag: str = "") -> None
    # outputs stitched/<series>_stitched{tag}.jpg, _stitched_lines{tag}.jpg, _stitched_lines_small{tag}.jpg and
    # stitched/<series>_stitched{tag}.json = {"x0", "y1", "ft", "W", "H", "kinds": {sid: kind}}
    # usage: stitch.py SERIES [FT_PER_PX] [--kinds a,b,c] [--tag NAME]   (tag "NAME" -> "_NAME")

# tiling.py
def placed_transform(sid: str)        # first of stitch.KINDS that has transform.json

# seam_look.py
MARGIN_FT = 500.0                     # display only
def main(series: str, a: str, b: str, before_tag: str = "_tiled", after_tag: str = "") -> Path
    # usage: seam_look.py SERIES SHEET_A SHEET_B   (sheet names without the series)
```

`seam_look.main` builds the picture as follows:

- Read `agree/<series>_agree.json`'s ties between `<series>/<a>` and `<series>/<b>`, in either order.
- Crop `stitched/<series>_stitched_lines{before_tag}.jpg` and `..._lines{after_tag}.jpg` to the box around all those ties' before and after positions, plus `MARGIN_FT`. Each crop uses its own picture's sidecar `x0`, `y1`, `ft`.
- On each crop, draw:
  - every tie's crossing on sheet a, filled circle 7 px, orange (0, 140, 255);
  - its crossing on sheet b, filled circle 7 px, blue (255, 80, 0);
  - a 3 px magenta (255, 0, 255) line joining the two;
  - "neither" ties with an extra 3 px yellow (0, 230, 255) ring of 12 px.
  - Use the before positions on the before crop and the after positions on the after crop.
- Put the two crops side by side, each scaled so that its longer side is at most 3,900 px (pictures stay under 8,000 px a side; display only).
- Write a key line at the top of each crop: "BEFORE (Part 1 only)" / "AFTER (with tie points)", then "orange = sheet A's crossing, blue = sheet B's, magenta joins the same printed crossing, yellow ring = not on today's map; marks 7 px".
- Save to `agree/<series>_seam_<a>_<b>.jpg` and return the path.

- [ ] **Step 1: Make the changes as specified**

- In `stitch.py`, replace the inline `("placed_lines", "placed")` with `kinds`.
- Write the sidecar JSON next to the pictures.
- Parse `--kinds` (comma list) and `--tag` in `__main__`. The positional `FT_PER_PX` stays optional, with default 6.0.
- In `tiling.py`, `placed_transform` loops over `stitch.KINDS` (import `stitch`).

- [ ] **Step 2: Check that the existing call still works on 1921**

Run: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python scripts/spikes/street-fingerprint-2026-11-27/tiling.py 1921`
Expected: 14 sheet lines. Bayview's row now comes from `placed_agree` and reads differently from `repick.py`'s run. No traceback.

- [ ] **Step 3: Commit**

```bash
pgrep -fl "sfzmaps build"
git add scripts/spikes/street-fingerprint-2026-11-27/stitch.py scripts/spikes/street-fingerprint-2026-11-27/tiling.py scripts/spikes/street-fingerprint-2026-11-27/seam_look.py
git commit -m "spike: stitch reads the agreed placements first; picture of one seam before and after

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM"
```

---

### Task 5: 1921 pictures, checks and recorded numbers

**Files:**
- Modify: `docs/superpowers/specs/2026-11-27-sheets-agree-design.md` (the `## Results` section)

**Interfaces:**
- Consumes: Task 3's `agree/1921_agree.json`; Task 4's `stitch.main` / `seam_look.main` CLIs.
- Produces: the stitched pictures (before and after), seam pictures, and the Results section.

- [ ] **Step 1: Keep the step-3-only picture for comparison**

Run: `cp data/place/street-fingerprint/stitched/1921_stitched_lines_small.jpg data/place/street-fingerprint/stitched/1921_stitched_lines_small__step3.jpg`
Expected: no output.

- [ ] **Step 2: Stitch the Part 1 picture and the agreed picture** (two independent commands: run them in parallel)

Run: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python scripts/spikes/street-fingerprint-2026-11-27/stitch.py 1921 6.5 --kinds placed_tiled,placed_lines,placed --tag tiled`
Run: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python scripts/spikes/street-fingerprint-2026-11-27/stitch.py 1921 6.5`

Expected:
- Each prints 14 sheet lines, with `(placed_tiled)` or `(placed_agree)`; under `placed_tiled` Lake Merced shows `(placed_tiled)` too, because Task 3 wrote it there.
- Each sheet's coarse-grid error is below 0.1 page px.
- The pictures are `stitched/1921_stitched_lines_tiled.jpg` and `stitched/1921_stitched_lines.jpg`, each with a `.json` sidecar.

- [ ] **Step 3: Draw the seam the owner pointed at (Glen Park / Sunnyside), and the pair with the most "neither" ties**

Run: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python scripts/spikes/street-fingerprint-2026-11-27/seam_look.py 1921 20180102094348509 20180102100525362`
Then run the same command with the first pair in Task 3's "by pair" printout, if that is a different pair.
Expected: each prints the written path `.../agree/1921_seam_<a>_<b>.jpg`.

- [ ] **Step 4: Look at the pictures**

Open these with the Read tool:
- `stitched/1921_stitched_lines_small.jpg`: Bayview should now fill the south-east corner (Hunters Point), and no sheet should be doubled over Potrero.
- the seam pictures: in the "after" crop, magenta joins should be shorter, and no street should be bent visibly where the tie points were added.

Write down what is seen, in plain words. The check is by eye.

- [ ] **Step 5: Checks.** If any check fails, stop and report the numbers and pictures; do not tune.

| # | Check | Expected |
|---|---|---|
| 1 | Picks | Every sheet picks candidate 1, except Bayview, which picks candidate 4 |
| 2 | Bayview | Its centre is tens of ft from today's (measured about 40), not 3,958 |
| 3 | Lake Merced | It picks candidate 1, lines reused, centre 68.7 ft |
| 4 | The other 12 | Each centre distance equals its `placed/…/result.json` `centre_vs_today_ft` (rounded) |
| 5 | Seams | For "neither" and "one today", the median distance apart after is lower than before |
| 6 | Pinned control points | Each sheet's control-point median distance from its target is reported before and after. If any median grew, report which sheets: this is a finding for the owner, not a stop |
| 7 | By eye | Step 4 found no new seam, stray line or bent street |

- [ ] **Step 6: Record the results**

Replace `(Filled in by the plan's last task.)` in the spec's `## Results` section with:
- a table of the 14 sheets: candidate picked, value against the next best, centre from today's after Part 1 and after Part 2, tie points added, control residual median before and after;
- the Bayview and Lake Merced outcomes in one line each;
- the seam table by kind: count, median, p90 and max apart, before and after;
- the Glen Park / Sunnyside pair's own line;
- the passes and pi;
- the paths of the pictures;
- what was seen in step 4;
- the checks, each marked passed or failed.

Use the numbers from `agree/1921_agree.json` and the printouts, never rounded estimates from this plan.

- [ ] **Step 7: Commit**

```bash
pgrep -fl "sfzmaps build"
git add ../docs/superpowers/specs/2026-11-27-sheets-agree-design.md
git commit -m "spike: 1921 sheets agree: picks, seam distances before and after, pictures

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM"
```
