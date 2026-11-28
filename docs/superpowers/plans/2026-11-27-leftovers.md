# Sheets-Agree Leftovers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Do every leftover review finding of the sheets-agree spike, plus the ones found in a second pass, then
make the pictures and numbers that show the owner the 36 "different today" seam crossings and the pair of sheets
behind his Glen Park crop, without moving anything already in the 1921 results.

**Architecture:**
- Guards and tests in the pure modules (`agree.py`, `seams.py`) and the seam picture (`seam_look.py`).
- `agree_series.py` writes each run whole or not at all and records which crossing of today's map each tie's sheets
  matched; `rerun_check.py` proves a rerun changed nothing else.
- Every script of the spike parses its arguments with `argparse`, matching its usage text; no line over 120.
- Two new picture scripts on a shared helper (`warpbox.py`): `diff_today.py` (Part B) and `spot_look.py` (Part C).

**Tech Stack:** Python, numpy, scipy, shapely 2, geopandas, rasterio.features, cv2, argparse,
`sfzmaps.transform.SheetTransform`, `sfzmaps.place.inputs` / `measures`, the spike's `sheetdata`, `run_series`.

**Spec:** `docs/superpowers/specs/2026-11-27-leftovers-design.md` (read it first; it holds the recon numbers). The
earlier spec it builds on: `docs/superpowers/specs/2026-11-27-sheets-agree-design.md`.

## Global Constraints

- Work in `/Users/sbuss/workspace/sfzoning/.claude/worktrees/placement-one-process/pipeline`, branch
  `placement-one-process`. Commits stay local and are never pushed.
- Run every command from `pipeline/`, one plain command at a time (no `&&`, no `cd`, no heredocs).
- Python: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python <script>`. Written below as `PY <script>`;
  always type the full prefix.
- Tests: `SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python -m pytest scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py -q`
  (written below as `TESTS`). Only this file, never the full suite. 19 pass before this plan.
- `S` below means `scripts/spikes/street-fingerprint-2026-11-27`; `D` means `data/place/street-fingerprint`.
- Cost $0. No paid API call, no GPL-family dependency, no change to `pipeline/src/` or `pipeline/inputs/`.
- Before every commit `pgrep -fl "sfzmaps build"` must print nothing. Every commit message ends with:
  ```
  Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM
  ```
- Never commit anything under `pipeline/data/`.
- No line over 120 characters in any file you write or change; every new file starts with a docstring in the
  spike's style (`"""SPIKE (2026-11-27): ..."""`) that says what it does and why, with a `usage:` line for scripts.
- `rerun_check.py --pictures` runs the picture check in addition to the transform and record checks.
- No new number in a method. Display constants are commented `# display only: ...`, engineering ones
  `# engineering: ...` with their source. The numbers this plan fixes are listed where they are used.
- Nothing already in the 1921 results may change, except: each tie gains `today_a` / `today_b`, each stitched
  sidecar gains `grid_error_px`, and the new files. Task 6 proves it against the snapshot taken in Task 1.
- Pictures for the owner: bold marks (3 px or wider), under 8,000 px a side, each opening with "RESULT:" and a key
  that states the drawn widths.
- If a check prints something other than what is expected, stop and report it; do not tune.

## Review Focus

1. **A run interrupted while writing.** The old `placed_tiled/`, `placed_agree/` and record must stay whole and
   readable. Test in Task 2 (`test_an_interrupted_write_leaves_the_old_set_whole`).
2. **Leftovers of an earlier interrupted run** (`.<series>.new` folders). They are removed by the next write and
   never read. Test in Task 2 (`test_writing_a_series_swaps_in_the_whole_new_set`).
3. **A box outside the stitched picture** for a seam picture. A clear message, not a division by zero. Test in Task 1.
4. **A crossing of today's map with no street name** in Part B. Refused by name, not silently classed. Test in Task 4.
5. **A band of the line window where one sheet has no ink** in Part C. Reported as no reading, not as a position.
   Test in Task 5.

---

## File Structure

All under `pipeline/scripts/spikes/street-fingerprint-2026-11-27/` unless a path says otherwise.

- Modify `agree.py` (items 7, 8 via tests, 11, mine A2, A3), `seams.py` (item 6), `seam_look.py` (items 4, 5, A6).
- Modify `agree_series.py` (items 1, 2, 10; `today_a` / `today_b` in the record). Create `rerun_check.py`.
- Modify `stitch.py` (items 3, 12, A4, A5, A10), `tiling.py` (A7), `place_fp.py`, `place_city.py` (A8),
  `districts.py` (A9), and every file with a line over 120 (item 9, A1).
- Create `warpbox.py` (one sheet warped into a map box), `diff_today.py` (Part B), `spot_look.py` (Part C).
- Modify `test_fingerprint.py`; `docs/superpowers/specs/2026-11-27-leftovers-design.md` (Results);
  `docs/superpowers/specs/2026-11-27-sheets-agree-design.md` (the item 12 sentence).

Item numbers are the design doc's (1-12 from the reviews, A1-A10 mine). Each appears in exactly one task below.

---

### Task 1: Snapshot; guards and tests in `agree.py`, `seams.py`, `seam_look.py`

Items 4, 5, 6, 7, 8, 11, A2, A3, A6.

**Files:**
- Modify: `S/agree.py` (imports; `kept_outline`; `_log_scale_fit`)
- Modify: `S/seams.py` (`spread_at`)
- Modify: `S/seam_look.py` (docstring, `_panel`, `main`, `__main__`)
- Test: `S/test_fingerprint.py` (new tests at the end of the file)

**Interfaces:**
- Produces: the snapshot `D/leftovers-check/before/` (`placed_tiled/1921/`, `placed_agree/1921/`, `agree/`,
  `stitched/`), used by Tasks 2, 3 and 6.
- Produces: `seam_look.main(series: str, a: str, b: str, before_tag: str = "_tiled", after_tag: str = "") -> Path`
  (unchanged signature). CLI: `seam_look.py SERIES SHEET_A SHEET_B [--before-tag NAME] [--after-tag NAME]`, defaults
  `tiled` and `` (stitch's default picture).

- [ ] **Step 1: Take the snapshot (before anything is rewritten)**

Run each:
- `mkdir -p D/leftovers-check/before/placed_tiled`
- `mkdir -p D/leftovers-check/before/placed_agree`
- `cp -R D/placed_tiled/1921 D/leftovers-check/before/placed_tiled/`
- `cp -R D/placed_agree/1921 D/leftovers-check/before/placed_agree/`
- `cp -R D/agree D/leftovers-check/before/`
- `cp -R D/stitched D/leftovers-check/before/`

Expected: no output; `ls D/leftovers-check/before/placed_agree/1921` lists 14 sheets.

- [ ] **Step 2: Write the failing tests** (append to `S/test_fingerprint.py`)

```python
def test_kept_area_lands_on_the_map_the_right_way_up():
    mask = np.zeros((50, 80), bool)
    mask[10:40, 5:75] = True
    mask[10:20, 5:15] = False                   # a notch at the page's top-left (low rows are the top of the page)
    kept = agree.kept_outline(mask)
    assert kept.area == pytest.approx(70 * 30 - 10 * 10)
    assert not kept.contains(shapely.Point(10, 15)) and kept.contains(shapely.Point(10, 35))
    foot = agree.footprint(kept, (2.0, 0.0, np.array([1000.0, 5000.0])))
    assert foot.area == pytest.approx(4 * (70 * 30 - 10 * 10))
    # the page's top is north: rows 10-40 land at y 4,980-4,920; a sign slip in the flip gives 5,020-5,080 (mirrored)
    assert foot.bounds == pytest.approx((1010.0, 4920.0, 1150.0, 4980.0))
    assert not foot.contains(shapely.Point(1020.0, 4970.0))     # the notch (page row 15)
    assert foot.contains(shapely.Point(1020.0, 4930.0))         # page row 35, below it


def test_kept_outline_refuses_a_page_with_nothing_kept():
    with pytest.raises(ValueError, match="keeps nothing"):
        agree.kept_outline(np.zeros((5, 5), bool))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_scale_fit_refuses_a_ground_that_is_not_finite(bad):
    box = shapely.box(0, 0, 1, 1)
    s = {k: [agree.Cand(1.0, box, math.log(9866.0) + 0.01 * n)] for n, k in enumerate("ABCD")}
    s["B"].append(agree.Cand(1.0, box, bad))
    with pytest.raises(ValueError, match="sheet B candidate 2 .*not finite"):
        agree.scale_fit(s, {k: 0 for k in s})


def test_scale_fit_refuses_a_series_share_of_exactly_one():
    # measured (plan-scratch p10/p11): A's and C's picks have the same G to the last bit, so B (whose two others they
    # are) has no spread and no scale evidence, yet B's far candidate still sets the uniform part's range.  A's and
    # C's candidates all sit at the series' G, so EM gives the uniform part no share: pi = 1.0 exactly.
    box, g = shapely.box(0, 0, 1, 1), math.log(9866.0)
    s = {"A": [agree.Cand(1.0, box, g)], "B": [agree.Cand(1.0, box, g + 1e-6), agree.Cand(1.0, box, g - 3.0)],
         "C": [agree.Cand(1.0, box, g)]}
    with pytest.raises(RuntimeError, match="pi is 1.0"):
        agree.scale_fit(s, {"A": 0, "B": 0, "C": 0})


def test_a_sheet_without_control_points_has_no_spread():
    s = seams.Sheet(page=np.array([[0.0, 0.0]]), T=_IdentityT([]), foot=shapely.box(0, 0, 1, 1), today={},
                    ft_per_px=1.0)
    with pytest.raises(ValueError, match="no control points"):
        seams.spread_at(s, 0, _cvec)


def test_seam_picture_refuses_a_box_outside_the_picture_or_without_area():
    import seam_look
    img = np.zeros((100, 100, 3), np.uint8)
    side = {"x0": 0.0, "y1": 1000.0, "ft": 10.0}               # the picture covers x 0-1,000 ft, y 0-1,000 ft
    none, flags = np.zeros((0, 2)), np.zeros(0, bool)
    with pytest.raises(ValueError, match="outside the picture"):
        seam_look._panel(img, side, (5000.0, 900.0, 6000.0, 800.0), none, none, flags, "BEFORE")
    with pytest.raises(ValueError, match="no area"):
        seam_look._panel(img, side, (100.0, 500.0, 100.0, 400.0), none, none, flags, "BEFORE")
```

- [ ] **Step 3: Run them to see them fail**

Run: `TESTS`
Expected: 5 failed, 21 passed. The footprint test and the pi = 1 test pass already: items 8 and 11 lacked tests,
not behaviour. The 5 failures are the empty mask, the two non-finite grounds, the spread and the seam crop.

- [ ] **Step 4: Implement**

- `agree.py`: add `import shapely.geometry` beside `import shapely` (item 7).
- `agree.kept_outline(mask)`: first line raises `ValueError("kept_outline: the frame cut keeps nothing of this page")`
  when `not mask.any()` (A2).
- `agree._log_scale_fit`: first, for every sheet `s` and candidate index `k`, raise
  `ValueError(f"_log_scale_fit: sheet {s} candidate {k + 1} has a ground G that is not finite (log G = {c.log_g}); "
  "its scale cannot be compared")` when `not math.isfinite(c.log_g)` (A3). Keep the pi guard and its behaviour;
  replace its message with: `f"_log_scale_fit: the fitted series share pi is {pi}, not strictly between 0 and 1: one
  side of the scale mixture explains every candidate alone (seen when other sheets' picks share one G to the last
  bit, as the same input placed twice would)"`, and put above it a comment naming the test that reaches it (item 11).
- `seams.spread_at`: raise `ValueError("spread_at: the sheet has no control points, so there is no nearest one to
  measure from")` when `sheet.T.gcps` is empty (item 6).
- `seam_look._panel` (item 4): after computing the sorted `c0, c1, r0, r1` and before clamping, raise
  `ValueError(f"{title}: the box {box} (ft) has no area at {side['ft']} ft per px")` when `c1 == c0 or r1 == r0`;
  after clamping, raise `ValueError(f"{title}: the box {box} (ft) lies outside the picture ({img.shape[1]} x
  {img.shape[0]} px from x0 {side['x0']:.0f}, y1 {side['y1']:.0f} at {side['ft']} ft per px)")` when
  `c1 <= c0 or r1 <= r0`.
- `seam_look.main` (item 5): load each panel's sidecar first; if either sheet is missing from its `kinds`, raise
  `SystemExit(f"{series}_stitched{tag}.jpg was drawn without {missing}")`; take each sheet's crossings with
  `_world(sid, side["kinds"][sid], idx)` (the folder that picture was drawn from), keeping the existing
  first/second loop; print `f"{title}: {sa} from {side['kinds'][sa]}, {sb} from {side['kinds'][sb]}"`. Titles stay
  "BEFORE (Part 1 only)" / "AFTER (with tie points)" for the default tags; otherwise
  `f"BEFORE ({series}_stitched{before_tag})"` / `f"AFTER ({series}_stitched{after_tag})"`. The output name gains
  `f"__{before_tag.lstrip('_') or 'default'}_vs_{after_tag.lstrip('_') or 'default'}"` only when the tags are not
  the defaults, so the default picture keeps its name and its bytes.
- `seam_look.__main__` (A6): `argparse` with positionals `series`, `sheet_a`, `sheet_b` and options
  `--before-tag` (default `"tiled"`) and `--after-tag` (default `""`); a tag `t` is passed as `"_" + t if t else ""`.
  Update the docstring's usage line and its sentence on which pictures and placements it reads.

- [ ] **Step 5: Run the tests**

Run: `TESTS`
Expected: `26 passed`.

- [ ] **Step 6: Check the seam picture still comes out the same, and that the tags now follow the picture**

Run: `PY S/seam_look.py 1921 20180102094348509 20180102100525362`
Expected: `BEFORE (Part 1 only): ... from placed_tiled ...`, `AFTER (with tie points): ... from placed_agree ...`,
`119 shared crossings (19 neither)` and the path.

Run: `cmp D/agree/1921_seam_20180102094348509_20180102100525362.jpg D/leftovers-check/before/agree/1921_seam_20180102094348509_20180102100525362.jpg`
Expected: no output (byte-identical).

Run: `PY S/seam_look.py 1921 20180102094348509 20180102100525362 --before-tag step3`
Expected: the BEFORE line reads `from placed` for both sheets; path ends `__step3_vs_default.jpg`.

Run: `PY S/seam_look.py 1921 20180102094348509`
Expected: `error: the following arguments are required: sheet_b`, exit 2.

- [ ] **Step 7: Commit**

```bash
pgrep -fl "sfzmaps build"
git add scripts/spikes/street-fingerprint-2026-11-27/agree.py scripts/spikes/street-fingerprint-2026-11-27/seams.py scripts/spikes/street-fingerprint-2026-11-27/seam_look.py scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py
git commit -m "spike: clear refusals and tests for footprints, scale fit, spreads and seam crops; seam picture follows its tags

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM"
```

---

### Task 2: `agree_series.py` writes whole runs and records today's matches; rerun 1921 and prove nothing moved

Items 1, 2, 10, and the record fields Part B needs.

**Files:**
- Modify: `S/agree_series.py` (docstring, `clear_written` replaced by `write_series`, the `by_kind` block, the tie
  record, the write block, `__main__`)
- Create: `S/rerun_check.py`
- Test: `S/test_fingerprint.py` (replace `test_clearing_a_series_removes_only_its_own_two_output_folders`; add
  `import json` to the imports)

**Interfaces:**
- Consumes: the snapshot from Task 1.
- Produces:
  ```python
  # agree_series.py
  def write_series(series: str, transforms: dict, record: dict, out=None) -> list
      # transforms = {"placed_tiled": {sid: transform json dict}, "placed_agree": {...}}; returns the live folders
  # each tie in agree/<series>_agree.json gains "today_a", "today_b": int index into sheetdata.city()["xy"] or null
  # rerun_check.py, usage: rerun_check.py SERIES SNAPSHOT [--pictures]
  def same_transforms(series: str, snap: Path) -> list[str]           # differences; [] when byte-identical
  def same_record(old: dict, new: dict, added: set[str]) -> list[str] # differences outside the added tie fields
  def same_pictures(series: str, snap: Path) -> list[str]             # stitched pictures and seam pictures
  ```

- [ ] **Step 1: Replace the clearing test with these two failing tests**

```python
def _tj(n):
    return {"smoothing": 0.1, "gcps": [{"px": float(n), "py": 0.0, "wx": 0.0, "wy": 0.0, "source": "auto",
                                        "enabled": True}]}


def _old_set(out):
    for name in ("placed_tiled", "placed_agree", "placed_lines"):
        for sheet in ("1921/dropped", "1921/kept", "1948/other"):
            f = out / name / sheet / "transform.json"
            f.parent.mkdir(parents=True)
            f.write_text("old")
    (out / "agree").mkdir()
    (out / "agree" / "1921_agree.json").write_text("old record")


def test_writing_a_series_swaps_in_the_whole_new_set(tmp_path):
    import agree_series
    _old_set(tmp_path)
    (tmp_path / "placed_agree" / ".1921.new" / "junk").mkdir(parents=True)      # an interrupted earlier run's leftover
    new = {name: {"1921/kept": _tj(1), "1921/added": _tj(2)} for name in ("placed_tiled", "placed_agree")}
    agree_series.write_series("1921", new, {"ties": []}, tmp_path)
    for name in ("placed_tiled", "placed_agree"):
        assert sorted(p.name for p in (tmp_path / name).iterdir()) == ["1921", "1948"]     # no .new / .old left
        assert sorted(p.name for p in (tmp_path / name / "1921").iterdir()) == ["added", "kept"]
        assert json.loads((tmp_path / name / "1921" / "kept" / "transform.json").read_text()) == _tj(1)
        assert (tmp_path / name / "1948" / "other" / "transform.json").read_text() == "old"
    assert (tmp_path / "placed_lines" / "1921" / "dropped" / "transform.json").read_text() == "old"
    assert json.loads((tmp_path / "agree" / "1921_agree.json").read_text()) == {"ties": []}
    assert sorted(p.name for p in (tmp_path / "agree").iterdir()) == ["1921_agree.json"]
    with pytest.raises(ValueError, match="not a series name"):
        agree_series.write_series("..", new, {}, tmp_path)


def test_an_interrupted_write_leaves_the_old_set_whole(tmp_path):
    import agree_series
    _old_set(tmp_path)
    bad = {"placed_tiled": {"1921/kept": _tj(1), "1921/broken": {"gcps": object()}},
           "placed_agree": {"1921/kept": _tj(1)}}
    with pytest.raises(TypeError):
        agree_series.write_series("1921", bad, {"ties": []}, tmp_path)
    for name in ("placed_tiled", "placed_agree"):
        assert sorted(p.name for p in (tmp_path / name / "1921").iterdir()) == ["dropped", "kept"]
        assert (tmp_path / name / "1921" / "kept" / "transform.json").read_text() == "old"
    assert (tmp_path / "agree" / "1921_agree.json").read_text() == "old record"
```

- [ ] **Step 2: Run them to see them fail**

Run: `TESTS`
Expected: the two new tests fail (`write_series` does not exist); 25 passed.

- [ ] **Step 3: Implement**

- `write_series(series, transforms, record, out=None)` (item 10), replacing `clear_written`. `out` defaults to
  `sheetdata.OUT`. Same series-name check as before (`ValueError(f"not a series name: {series!r}")`), before
  touching anything. Order, which the tests pin:
  1. For each name in `transforms`: remove `out/name/.{series}.new` and `.{series}.old` if present (this script's own
     leftovers); create `.{series}.new`; write each `sid`'s `transform.json` as `json.dumps(tj)` under
     `.{series}.new/<sheet>/` (refuse a `sid` of another series with `ValueError`).
  2. Write the record to `out/agree/{series}_agree.json.tmp` (`json.dumps(record, indent=1, default=float)`).
  3. For each name: rename the live `out/name/{series}` (if any) to `.{series}.old`, rename `.{series}.new` to
     `{series}`, remove `.{series}.old`.
  4. `os.replace` the `.tmp` onto `{series}_agree.json`. Return the live folders.
- `main`: build `transforms` with `runner._transform_json(T, "auto")` for `placed_tiled` (`base`) and
  `placed_agree` (`refit`) and call `write_series(series, transforms, out)` when writing; print
  `f"wrote {folder} ({len(cands)} sheets)"` per folder.
- The `by_kind` dict comprehension becomes a plain loop that builds one mask per kind (item 2).
- Each tie record gains `"today_a": None if ta is None else int(ta)` and the same for `today_b`, where
  `ta = sheets[t.a].today.get(t.i)`, `tb = sheets[t.b].today.get(t.j)`.
- `__main__` (item 1): `argparse`, positional `series`, flag `--no-write` (`action="store_true"`). Docstring: say a
  run is written whole beside the old one and swapped in, so a reader sees one run or the other, never a mix.
- `rerun_check.py`: a docstring in the spike's style. `same_transforms` compares every
  `placed_tiled|placed_agree/<series>/<sheet>/transform.json` with the snapshot byte for byte (same sheet sets too);
  for a differing file it reports the largest move of any control point (world ft). `same_record` compares, for every
  key of the old record, the new value with `==` (ties pairwise, each old tie's keys only), and lists any new tie key
  outside `added`. `same_pictures` compares every `stitched/{series}_stitched*.jpg` and `agree/{series}_seam_*.jpg`
  of the snapshot with the live file byte for byte, and each `stitched/{series}_stitched*.json` on the snapshot's keys
  only. `__main__`: print one line per check (`"placed_tiled: 14 sheets byte-identical"`, `"record: identical apart
  from the added tie fields today_a, today_b"`, `"pictures: N byte-identical, M sidecars identical on their old
  keys"`) or every difference, and exit 1 when there is any.

- [ ] **Step 4: Run the tests**

Run: `TESTS`
Expected: `27 passed`.

- [ ] **Step 5: The argument order works, and the printout is unchanged**

Run: `PY S/agree_series.py --no-write 1921 > D/leftovers-check/run_nowrite.txt`
Then: `diff D/leftovers-check/run_nowrite.txt D/agree/run_after_fix.txt`
Expected: only the two `cleared the old ...` lines of the old file differ (it was a writing run).

Run: `PY S/agree_series.py`
Expected: `error: the following arguments are required: series`, exit 2.

- [ ] **Step 6: Rerun 1921 with writing, and prove nothing moved**

Run: `PY S/agree_series.py 1921 > D/agree/run_leftovers.txt`
Expected: the printout equals `run_nowrite.txt` plus two `wrote ...` lines (check with
`diff D/leftovers-check/run_nowrite.txt D/agree/run_leftovers.txt`).

Run: `PY S/rerun_check.py 1921 D/leftovers-check/before`
Expected: `placed_tiled: 14 sheets byte-identical`, `placed_agree: 14 sheets byte-identical`, `record: identical
apart from the added tie fields today_a, today_b`; exit 0. (The `--no-write` rerun of 2026-11-27 reproduced the
printout exactly.) Any other line: stop and report it.

- [ ] **Step 7: Commit**

```bash
pgrep -fl "sfzmaps build"
git add scripts/spikes/street-fingerprint-2026-11-27/agree_series.py scripts/spikes/street-fingerprint-2026-11-27/rerun_check.py scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py
git commit -m "spike: agree_series writes a run whole or not at all, records today's matches per tie; rerun check

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM"
```

---

### Task 3: Every script's arguments match its usage text; stitch records its warp error; no line over 120

Items 3, 9, 12 (the code), A1, A4, A5, A7, A8, A9, A10. No new tests: these are argument parsing, messages and a
recorded number, each checked by running the script.

**Files:**
- Modify: `S/stitch.py`, `S/tiling.py`, `S/place_fp.py`, `S/place_city.py`, `S/districts.py`
- Modify (line wraps only): every `S/*.py` that `awk` lists in Step 7

**Interfaces:**
- Produces: the stitched sidecar key `"grid_error_px": {sid: {"worst": float | None, "sampled": int}}`.
- CLI: `stitch.py SERIES [FT_PER_PX] [--kinds a,b,c] [--tag NAME]`; `tiling.py SERIES [SHEET]`;
  `place_fp.py [--side N] [--budget V] [--spikes K] [--annotated 0|1] [sheet ...]`;
  `place_city.py [--side N] [--budget V] [--spikes K] [--windows W] [sheet ...]`;
  `districts.py {set SID NAMES WHO | apply FILE | check}`.

- [ ] **Step 1: Record today's outputs of the two scripts that will be rerun**

Run: `PY S/tiling.py 1921 > D/leftovers-check/tiling_before.txt`
Run: `PY S/districts.py check > D/leftovers-check/districts_before.txt`
Expected: 14 sheet lines in the first file; one block per annotated scan in the second.

- [ ] **Step 2: `stitch.py`**
- `argparse` (items 3, A5): positional `series`, optional positional `ft_per_px` (`nargs="?"`, `type=float`,
  default 6.0), `--kinds` (comma list, default `",".join(KINDS)`), `--tag` (default `""`, passed as `"_" + tag`).
- After the loop over sheets, `raise SystemExit(f"{series}: no sheet has a placement in {', '.join(kinds)}")` when
  nothing was placed (A4).
- Keep each sheet's coarse-grid error: `{"worst": float(err.max()) if len(err) else None, "sampled": int(len(err))}`
  in a dict written to the sidecar as `grid_error_px` (item 12); the printed line is unchanged.
- Docstring (A10): three pictures and a sidecar, the sidecar's keys including `grid_error_px`, lines under 120.

- [ ] **Step 3: `tiling.py`** (A7)
- `argparse`: positional `series`, optional positional `sheet`.
- With a sheet: set `run_series.CANDIDATES = agree_series.CANDIDATES` (import `agree_series`) before placing, so the
  list is the 12 candidates the picks chose from; a sheet without `data/warp/<sid>/transform.json` prints `-` for
  the check-only distance instead of failing.
- Fewer than two placed sheets: `raise SystemExit(f"{series}: fewer than two placed sheets, nothing to measure
  against")`.
- Docstring: the candidates are those of the three step 1 candidates, as in `agree_series.py`.

- [ ] **Step 4: `place_fp.py`, `place_city.py`, `districts.py`**
- `place_fp.main(argv)` / `place_city.main(argv)` (A8): replace the hand loop with `argparse` (`type=int` options,
  defaults as today, `--annotated` with `choices=(0, 1)`, positional `sheets` with `nargs="*"`), parsed with
  `parse_intermixed_args(argv)` so options may still come between sheet names. Rebuild the same `opt` dict
  (`{"--side": ..., ...}`) so the printed `options {...}` lines stay as they are.
- `districts.py` (A9): `argparse` with required subcommands `set SID NAMES WHO`, `apply FILE`, `check`; the
  docstring's usage lines match.

- [ ] **Step 5: Check the parsers**

Run each; expected in brackets (exit 2 for each error):
- `PY S/stitch.py 1921 --tag` [`error: argument --tag: expected one argument`]
- `PY S/stitch.py` [`error: the following arguments are required: series`]
- `PY S/stitch.py 1921 x` [`error: argument ft_per_px: invalid float value: 'x'`]
- `PY S/stitch.py nosuchseries` [`nosuchseries: no sheet has a placement in placed_agree, placed_lines, placed`, exit 1]
- `PY S/tiling.py` [`error: the following arguments are required: series`]
- `PY S/place_fp.py --side` [`error: argument --side: expected one argument`]
- `PY S/place_city.py --windows` [`error: argument --windows: expected one argument`]
- `PY S/districts.py` [`error: the following arguments are required: ...`]

- [ ] **Step 6: Check the reruns are unchanged**

Run: `PY S/tiling.py 1921 > D/leftovers-check/tiling_after.txt`, then
`diff D/leftovers-check/tiling_before.txt D/leftovers-check/tiling_after.txt` [no output].
Run: `PY S/districts.py check > D/leftovers-check/districts_after.txt`, then
`diff D/leftovers-check/districts_before.txt D/leftovers-check/districts_after.txt` [no output].
Run: `PY S/tiling.py 1921 20180102094325427`
Expected: `1921/20180102094325427: its 12 fitted candidates against the other sheets as placed`; candidate 4 about
67 ft from today's.

- [ ] **Step 7: No line over 120 anywhere in the spike** (item 9, A1)

Wrap every line that `awk 'length > 120 {print FILENAME":"FNR}' S/*.py` lists. Today that is `agree.py` (2),
`place_fp.py` (2), `run_series.py` (2), `seam_look.py` (1, unless Task 1 already rewrote it), `seams.py` (1, the
docstring), `sheetdata.py` (1), `stitch.py` (1, unless Step 2 already did), `test_fingerprint.py` (1). Wrapping
only: no change of behaviour.
Run: `awk 'length > 120 {print FILENAME":"FNR}' S/*.py`
Expected: no output. Then `TESTS`: `27 passed`.

- [ ] **Step 8: Commit**

```bash
pgrep -fl "sfzmaps build"
git add scripts/spikes/street-fingerprint-2026-11-27/
git commit -m "spike: argparse for every script whose usage and parsing disagreed; stitch records its warp error; lines under 120

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM"
```
(`git status` first: only `.py` files of the spike may be staged.)

---

### Task 4: Part B, the "different today" pictures and numbers (`warpbox.py`, `diff_today.py`)

**Files:**
- Create: `S/warpbox.py`, `S/diff_today.py`
- Test: `S/test_fingerprint.py`

**Interfaces:**
- Consumes: `today_a` / `today_b` in `agree/<series>_agree.json` (Task 2).
- Produces (Task 5 uses `warpbox`):
  ```python
  # warpbox.py: one sheet's page warped into a north-up box of the map
  def world_grid(x0: float, y1: float, ft: float, W: int, H: int) -> np.ndarray   # (H*W, 2) ft, px centres, row-major
  def placement(sid: str, kind: str) -> SheetTransform        # sheetdata.OUT / kind / sid / "transform.json"
  def own_ft_per_px(sid: str, kind: str) -> float             # placement(...).median_scale_ft_per_px((h, w))
  def warp_box(sid: str, kind: str, world: np.ndarray, H: int, W: int) -> tuple[np.ndarray, np.ndarray]
      # (grey (H, W) uint8: inputs.erased_page sampled bilinearly through measures.Today(T, shape).to_page, white
      #  off the page; kept (H, W) bool: inputs.frame_cut sampled nearest, False off the page)
  # diff_today.py, usage: diff_today.py SERIES
  def street_names(streets, tree, xy, retired: bool) -> frozenset[str]
  def street_relation(a: frozenset, b: frozenset) -> str      # "same streets" | "shares a street" | "no street shared"
  def main(series: str) -> list[Path]
  ```

- [ ] **Step 1: Write the failing test**

```python
def test_two_crossings_of_today_are_told_apart_by_their_street_names():
    import diff_today
    f = frozenset
    rel = diff_today.street_relation
    assert rel(f({"DETROIT ST", "MONTEREY BLVD"}), f({"MONTEREY BLVD", "DETROIT ST"})) == "same streets"
    assert rel(f({"MISSION ST", "ROLPH ST"}), f({"MISSION ST", "NIAGARA AVE"})) == "shares a street"
    assert rel(f({"BERNAL HEIGHTS BLVD", "NEVADA ST", "POWHATTAN AVE"}), f({"NEVADA ST", "POWHATTAN AVE"})) \
        == "shares a street"
    assert rel(f({"DEL VALE AVE", "ENCLINE CT"}), f({"MARIETTA DR", "REPOSA WAY"})) == "no street shared"
    with pytest.raises(ValueError, match="no street name"):
        rel(f(), f({"MISSION ST"}))
```

- [ ] **Step 2: Run it to see it fail** — `TESTS`: 1 failed (no module `diff_today`), 27 passed.

- [ ] **Step 3: Implement `warpbox.py` and `diff_today.py`**

`street_names`: names (`streetname`) of `data/ref/streets.parquet` rows whose line passes within `ON_LINE_FT = 1e-6`
of `xy` (`STRtree.query(Point, predicate="dwithin", distance=ON_LINE_FT)`; engineering: the 72 crossings measured
lie on their lines to within 9.2e-10 ft). Active rows only for a crossing whose `city["status"]` is `"today"`, all
rows for a `"retired"` one. `street_relation` raises `ValueError` naming both sets when either is empty.

`main(series)`:
- Refuse with `SystemExit("... rerun agree_series.py: the record has no today_a / today_b")` if the fields are
  missing. Rows: the record's ties of kind `"different today"`, numbered from 1 in record order. Per row: sheets,
  crossing indices, today's two crossings `ca`, `cb` (`city["xy"]`), their names and relation, `gap_ft`, the
  record's `before_ft` / `after_ft`, each sheet's mark (its crossing under `placed_agree`), each mark's distance to
  its own and to the other match, and whether `cb` is `ca`'s nearest other crossing of today's map.
- Print one line per row and a summary: count per relation with min / median / max gap; count per sheet pair;
  how many `cb` are `ca`'s nearest; marks apart before / after (median, max); how many of the 72 marks lie nearer
  their own match. Write all of it to `agree/<series>_different_today.json`.
- Pictures, all opening with a title band
  `"RESULT: shared crossings that two sheets matched to different crossings of today's map (<relation>)"` and a key
  band:
  - `agree/<series>_different_today_overview.jpg`: `stitched/<series>_stitched_lines_small.jpg` (frame from
    `<series>_stitched.json`, scaled by its width / `W`) with each tie as a filled dot of radius 9 with a 2 px black
    edge, coloured by relation (same streets green (0,170,0), shares a street magenta (200,0,200), no street shared
    red (0,0,255), BGR), and its number beside it in bold black.
  - one sheet per relation, `agree/<series>_different_today_<relation with "_" for spaces>.jpg`, three ties per row.
    A tie is two panels, sheet A then sheet B, each `warp_box` of that sheet under `placed_agree` over a square of
    `BOX_FT = 600.0` (display only) centred between `ca` and `cb`, at `min(own_ft_per_px)` of the two sheets,
    enlarged `ENLARGE = 4` times with `INTER_NEAREST` (display only). On both panels: today's street centre lines
    (`city["lines"]` through the box) cyan (255,255,0) 3 px; a ring of radius 16, 4 px wide, at `ca` orange
    (0,140,255) and at `cb` blue (255,80,0). On panel A, A's mark as a filled orange dot of radius 7 with a 2 px
    black edge; on panel B, B's mark in blue. A caption band above each tie: `#n  A <sheet> / B <sheet>` and
    `today's crossings <gap> ft apart: <names a> | <names b>; the sheets' marks <after_ft> ft apart`.
    Key: "orange = sheet A, blue = sheet B; ring 4 px = the crossing of today's map each sheet matched; dot = the
    sheet's own printed crossing; cyan 3 px = today's street centre lines; 600 ft square, the scan's px shown 4 x 4".
  - Every picture under 8,000 px a side (assert it before writing).

- [ ] **Step 4: Run the test** — `TESTS`: `28 passed`.

- [ ] **Step 5: Run it on 1921**

Run: `PY S/diff_today.py 1921 > D/agree/1921_different_today.txt`
Expected summary (recon, `plan-scratch/p1`, `p8`): 36 ties; same streets 6, shares a street 27, no street shared
3; gaps 31.5-271.2 ft, median 77.5; 34 of 36 nearest; marks apart before median 22.9, after 21.0; 10 ties on
094317284 / 094333266. Open each picture with the Read tool: the rings and dots must be visible at a glance and each
panel must show the printed crossing near the dot. Any other count: stop and report.

- [ ] **Step 6: Commit**

```bash
pgrep -fl "sfzmaps build"
git add scripts/spikes/street-fingerprint-2026-11-27/warpbox.py scripts/spikes/street-fingerprint-2026-11-27/diff_today.py scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py
git commit -m "spike: pictures and numbers of the shared crossings matched to different crossings of today's map

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM"
```

---

### Task 5: Part C, one spot of the stitched picture before and after, sheet by sheet (`spot_look.py`)

**Files:**
- Create: `S/spot_look.py`
- Test: `S/test_fingerprint.py`

**Interfaces:**
- Consumes: `warpbox.world_grid`, `warpbox.warp_box`, `warpbox.own_ft_per_px`, `warpbox.placement` (Task 4).
- Produces:
  ```python
  # usage: spot_look.py SERIES X0 Y0 X1 Y1 --name NAME [--line-window XA XB --line-sheets A,B]
  BAND_FT = 250.0   # display only: rows of the line report, about one block of the old Glen Park grid (~290 ft)
  INK = 128         # the 1921 scans are black and white: ink is darker than mid-grey
  def line_offsets(ink_a: np.ndarray, ink_b: np.ndarray, x0: float, y1: float, ft: float, band_px: int) -> list
      # per band of band_px rows, north first (a shorter last band covers the rows left):
      # (y of the band's middle, x of a's line, x of b's line, b minus a), each line the column with the largest
      # number of inked rows in the band; (y, None, None, None) when either sheet has no ink in the band
  def main(series: str, box: tuple, name: str, line_window: tuple | None, line_sheets: tuple | None) -> Path
  ```

- [ ] **Step 1: Write the failing test**

```python
def test_line_offsets_read_each_sheets_line_band_by_band():
    import spot_look
    a, b = np.zeros((500, 60), bool), np.zeros((500, 60), bool)
    a[:, 10] = True                                   # a's line: column 10 all the way down
    b[:250, 22] = True                                # b's: column 22 in the north band, 25 in the south band
    b[250:, 25] = True
    r = np.arange(500)
    b[r, (r * 7) % 60] = True                         # hatching: a diagonal inks each column in few rows
    got = spot_look.line_offsets(a, b, x0=1000.0, y1=5000.0, ft=2.0, band_px=250)
    assert got == [(4750.0, 1021.0, 1045.0, 24.0), (4250.0, 1021.0, 1051.0, 30.0)]
    a[250:, :] = False
    assert spot_look.line_offsets(a, b, 1000.0, 5000.0, 2.0, 250)[1] == (4250.0, None, None, None)
```

- [ ] **Step 2: Run it to see it fail** — `TESTS`: 1 failed, 28 passed.

- [ ] **Step 3: Implement `spot_look.py`**

- Sheets: those of `run_series.sheets_of(series)` whose kept area, warped under `placed_tiled` or `placed_agree`,
  covers any px of the box. Picture scale `ft = min(own_ft_per_px(sid, "placed_agree"))` over them (the finest
  scan's own resolution). Colours in name order from six BGR colours: blue (255,90,0), orange (0,140,255), green
  (0,160,0), magenta (200,0,200), teal (160,160,0), brown (30,80,140); more than six sheets: `ValueError`.
- For each of `("placed_tiled", "BEFORE (Part 1; for these sheets the same as step 3)")` and
  `("placed_agree", "AFTER (with tie points)")`: warp every sheet; a grey panel = the darker of all sheets' grey
  (as `stitch.py` draws), today's block lines (`inputs._year_lots(series)` dissolved by `block_num`, as in
  `stitch.py`) red (0,0,230) 3 px; a colour panel = white multiplied, sheet by sheet, by its colour where
  `grey < INK` and kept, each sheet's kept-area edge (morphological gradient of `kept`, then dilated to 3 px) in its
  colour, and every tie of the record whose target lies in the box as two filled dots of radius 6 (each sheet's own
  placement of its crossing under that panel's kind, in its colour, 2 px black edge) joined by a 3 px black line.
- Layout: title band `"RESULT: <series> sheets at <name>, each warped onto today's map"`, a key band (colour swatch
  and sheet name per sheet; "left: as the stitched picture draws it, darker ink wins, today's block lines red 3 px;
  right: each sheet's ink in its colour (dark where two sheets' ink coincides), kept-area edge 3 px, dots = one
  shared crossing as each sheet places it, joined in black"), then rows BEFORE and AFTER, each grey | colour. Under
  8,000 px a side (assert).
- Numbers, printed and written to `agree/<series>_spot_<name>.json`: the box and `ft`; each sheet's share of the box
  under `placed_agree`; the record's ties in the box grouped by sheet pair and kind, with n and before / after
  median and max; with `--line-window`: `line_offsets` of the two `--line-sheets` before and after over the window
  (all rows of the box), and each covering sheet's count of scan crossings that its `placed_agree` placement puts
  inside the window.
- Picture: `agree/<series>_spot_<name>.jpg`. Usage text in the docstring states that the window must hold one
  north-south printed line of each of the two sheets (checked by eye on the colour panel).

- [ ] **Step 4: Run the test** — `TESTS`: `29 passed`.

- [ ] **Step 5: Run it on the Glen Park spot**

Run: `PY S/spot_look.py 1921 5996500 2095500 6001000 2100500 --name glen_park --line-window 5999940 6000080 --line-sheets 20180102094219795,20180102094348509 > D/agree/1921_spot_glen_park.txt`
Expected (recon, `plan-scratch/p2`-`p6`; report what it prints): four sheets, 094219795, 094254223, 094348509,
100525362; ties in the box 094219795|094348509: different today 2, neither 23, one today 6, same today 20 (neither:
before median 39.4, after 14.8); 094219795|100525362: 1, 3, 1, 1; 094348509|100525362: neither 9, same today 6;
line offsets about -14 to +21 ft before and +3 to +18 after; crossings in the window 0 for 094219795 and 094348509.
Open the picture with the Read tool and check, on the colour panels, that the window holds one north-south line of
each of the two sheets. Stop and report if it does not.

- [ ] **Step 6: Commit**

```bash
pgrep -fl "sfzmaps build"
git add scripts/spikes/street-fingerprint-2026-11-27/spot_look.py scripts/spikes/street-fingerprint-2026-11-27/test_fingerprint.py
git commit -m "spike: one spot of a series before and after, each sheet's ink in its own colour, with measured offsets

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM"
```

---

### Task 6: Rerun, prove nothing moved, make the pictures, write the answers

**Files:**
- Modify: `docs/superpowers/specs/2026-11-27-leftovers-design.md` (`## Results`)
- Modify: `docs/superpowers/specs/2026-11-27-sheets-agree-design.md` (the sentence "Every sheet's coarse warp grid is
  within 0.078 page px ...")

**Interfaces:** consumes every earlier task's CLI.

- [ ] **Step 1: Tests** — `TESTS`: `29 passed`.

- [ ] **Step 2: The placements and record still match the snapshot**

Run: `PY S/rerun_check.py 1921 D/leftovers-check/before`
Expected: both folders `14 sheets byte-identical`; record identical apart from `today_a, today_b`.

- [ ] **Step 3: Stitch the three pictures** (independent: run all three in parallel)

- `PY S/stitch.py 1921 6.5 > D/agree/stitch_leftovers.txt`
- `PY S/stitch.py 1921 6.5 --kinds placed_tiled,placed_lines,placed --tag tiled > D/agree/stitch_tiled_leftovers.txt`
- `PY S/stitch.py 1921 6.5 --kinds placed_lines,placed --tag step3 > D/agree/stitch_step3_leftovers.txt`

Expected: 14 sheet lines each, each worst grid error under 0.1 page px; each sidecar now has `grid_error_px` with 14
entries.

- [ ] **Step 4: Seam pictures** (after Step 3; the two default pairs in parallel, then the Glen Park pair)

- `PY S/seam_look.py 1921 20180102094348509 20180102100525362`
- `PY S/seam_look.py 1921 20180102094317284 20180102094325427`
- `PY S/seam_look.py 1921 20180102094219795 20180102094348509` (new: the pair behind the crop)

- [ ] **Step 5: The pictures did not change**

Run: `PY S/rerun_check.py 1921 D/leftovers-check/before --pictures`
Expected: every snapshot picture byte-identical (9 stitched jpgs, 2 seam jpgs), the 3 sidecars identical on their
old keys. A difference: stop and report which file (the drawing code is not meant to have changed).

- [ ] **Step 6: Parts B and C** (independent: run both in parallel)

- `PY S/diff_today.py 1921 > D/agree/1921_different_today.txt`
- `PY S/spot_look.py 1921 5996500 2095500 6001000 2100500 --name glen_park --line-window 5999940 6000080 --line-sheets 20180102094219795,20180102094348509 > D/agree/1921_spot_glen_park.txt`

Open every new picture with the Read tool and write down, in plain words, what each shows.

- [ ] **Step 7: Write the results**

In the leftovers design doc, replace `(Filled in by the plan's last task.)` with:
- Part A: one line per item (1-12, A1-A10): done, and the check that showed it (test name or command and output).
- How "nothing moved" was shown: Steps 2 and 5's output, and that the tests pass (29).
- Part B: the summary numbers from `agree/1921_different_today.txt` (counts per relation with gaps, per pair,
  nearest count, marks apart), and the four picture paths, each with a one-line caption that opens with "RESULT:"
  and says what to look at.
- Part C: which sheets, the tie numbers in the box, the line offsets band by band before and after, the crossings
  in the window, the cause in one plain paragraph ("a printed line with no crossing on it gets no tie" if the
  numbers bear it out), the picture paths (`agree/1921_spot_glen_park.jpg`,
  `agree/1921_seam_20180102094219795_20180102094348509.jpg`), and the questions to the owner from the doc, kept.
Use the printed numbers, never this plan's recon figures.

In the sheets-agree spec, replace the 0.078 sentence with the recorded values: the largest `grid_error_px.worst` of
each of `stitched/1921_stitched.json`, `_tiled.json`, `_step3.json` and which sheet, citing those files.

- [ ] **Step 8: Commit**

```bash
pgrep -fl "sfzmaps build"
git add ../docs/superpowers/specs/2026-11-27-leftovers-design.md ../docs/superpowers/specs/2026-11-27-sheets-agree-design.md
git commit -m "spike: leftovers done; different-today crossings and the Glen Park spot shown, with numbers

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01UjTgrmMkw47vRpiESqiKbM"
```
