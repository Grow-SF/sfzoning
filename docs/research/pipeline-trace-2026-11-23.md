# The pipeline as the code runs it: scan to website (traced 2026-11-23)

Traced from the code, not the README, at commit 28ff7cf of branch `worktree-issue-69` (main merged in at 22a23f1).
Four read-only traces, each citing file and line. Paths are under `pipeline/src/sfzmaps/` unless they start with
`site/` or `inputs/`. Lines marked **[unchecked]** came from a helper reader and were not double-checked. The pipeline
was not run for this.

The owner asked for: every step from a raw scan to the website; what differs by year; every hand override; every hard
cut-off used where a learned probability could be.

## Findings to come back to

1. **The website's scan layer comes from the first warp, not the sheet warp.** The paper tiles are built from
   `data/work/<S>/<sheet>/warped_paper.tif` (`stitch.py:64, 106, 130, 229`; `cli.py:293-330`). No code publishes
   anything from `data/warp`. The sheet warp's placement (`transform.json`, `correction.npz`,
   `warped.footprint.geojson`) is read only by the solver (`solver/page.py:208`, `prints.py:402`, `wordboxes.py:205`)
   and by `place/`.
2. **Only four maps publish solver districts:** 2000-digital, 1996-2000, 1990-1996 and 1980-1990 zoning
   (`districts/solved.py:52`). Every other map, 1921 included, publishes the paid vision reader's saved answers
   (`districts/assemble.py:676-684`). The `-1921` (and 1929-1980, height) solver stages produce a solve that nothing
   publishes.
3. **The scan-to-placement stages are frozen.** `edition-*`, `period-*`, `refdata` and `today` are frozen
   (`build.py:25-26, 122, 423-424`); a normal `sfzmaps build` runs only `warp-*` and the solver stages.
4. **The early placement stages and the old district reader are almost all picked cut-offs;** the sheet warp and the
   solver are mostly learned. See "Hard cut-offs".
5. **Hand corrections are large for 1960-1975:** about 41,000 lot rows in `overrides.csv`.
6. **Dead outputs:** `data/warp/*/warped.tif`, `warped_paper.tif`, `warped_paper.footprint.geojson`, and all of
   `data/warp/<period>-su` have no reader in `src` or `site`.
7. **A build-graph gap:** a `warp-<S>` stage's inputs leave out `inputs/<S>` (`build.py:457-458`), yet the warp reads
   the hand page patch there (`sheetwarp/run.py:91`, `apply.py:62`). A patch change alone does not make the stage
   stale.
8. **Not found:** how `<S>-paper.pmtiles` and `ref/blocks.pmtiles` reach the Blob store. No current script uploads
   them and neither is in `site/lib/published.json`.

## Re-checked and added later the same day

The owner asked whether this trace is correct. Re-read in the code by the session itself (not by a helper), and
found to hold: the frozen stages (`build.py:25-26, 83, 114-123`); the order of the per-sheet stages
(`runner.py:495, 506, 512, 555, 616`); the paper layer warped from `data/work/<S>/<sheet>/transform.json` and
stitched from `data/work` rasters (`cli.py:308-324`, `stitch.py:52-68`), with the site loading
`<S>/<S>-paper.pmtiles` (`site/lib/tiles.ts:26`); `data/warp` read only by `solver/*` and `place/`; the four solved
series (`districts/solved.py:52`); reader A for 1921-1948 and B from 1960 (`districts/series.py:17-25`); the counts
of reviews, seeds and override rows (counted from the files).

Not re-checked: the publishing and release steps, most of the cut-off list, and everything marked [unchecked].

Two things this trace did not say, found by the later audit of `place/` (`place-code-audit-2026-11-23.md`):

- **"The lots of the series' year" are not that year's records.** A lot counts as existing in a year when no later
  split or merge is recorded for it (`districts/lots.py:47-60, 94-96`), and the record of changes reaches back only
  to the late 1980s (per `lots.py:10-11`). For 1921-1980 "the year's lots" are modern lots with no recorded history,
  with modern block numbers.
- **The old rough placement matches a printed block number to today's block of that number**
  (`anchors.py:75-89`). 1921 prints an older numbering, so on 1921 most of those matches are wrong. Whether this is
  why 1921 needed pinned and hand-fitted placements has not been tested.

## Steps: raw scan to placed sheet

1. **Fetch.** `cli.fetch` (`cli.py:56`) mirrors the Drive folders into `data/raw/` (`drive.py:93`). No model.
2. **Reference data.** `cli.refdata` (`cli.py:84`) downloads DataSF lots and streets into `data/ref`
   (`datasf.py:233`).
3. **Find the sheets.** `pages.discover` (`pages.py:142`).
4. **Render.** `pages.render` (`pages.py:157`; called `runner.py:438`) writes `page.png`. PDFs: 300 dpi gray. Photos:
   RGB.
5. **Classify the page.** `reading.classify_page` (`reading.py:148`; `runner.py:495`): the paid vision model on a
   thumbnail; writes `page.json` (kind, boxes to mask). In a build only saved answers replay (`SFZMAPS_MAX_USD=0`,
   `build.py:577`).
6. **Read labels.** `reading.read_labels` (`reading.py:202`; `runner.py:505`): the same paid model on tiles; writes
   `labels.json`.
7. **Trace blocks.** `linework.extract_blocks`, `good_corners_px` (`linework.py:582, 846`) write `blocks_px.geojson`.
8. **Rough fit.** `anchors.match_labels`, `rough_fit`, `street_snap` (`anchors.py:75, 129, 225`) write `rough.json`.
   A seed in `inputs/<S>/seeds/` replaces it (`runner.py:561-578`). A review in `inputs/<S>/reviews/` skips steps
   8-10 (`runner.py:531`).
9. **Refine (corner matching).** `refine.refine` (`refine.py:278`; `runner.py:611`) writes `refine_raw.json`.
10. **Real change.** `refine.classify_changes` (`refine.py:430`; `runner.py:615`) writes `refine.json`,
    `changes.geojson`, `transform.json`.
11. **Score.** `score.score` (`score.py:217`; `runner.py:678`) writes `score.json`.
12. **First warp.** `warp.warp_sheet` (`warp.py:375`; `runner.py:685`) writes `warped.tif`.
13. **Paper warp.** `cli.paper` (`cli.py:294`) writes `warped_paper.tif` (cream tint, border rules erased) and the
    paper tiles. **This is the scan the site shows.**
14. **Sheet warp.** `sfzmaps warp S` (`sheetwarp/run.py:158, 120`): a first correction and a probabilistic one
    (`first.py:209`, `probabilistic.py:159`), one chosen (`scores.py:43`), both rasters re-warped (`apply.py:48`).
    Writes `data/warp/<S>/<sheet>/`. No model.

Build stages: `edition-<year>` and `period-<P>` run `run --year S`, then `paper --year S`, then `districts`
(`build.py:518-532`); frozen. `warp-<S>` runs `warp S` (`build.py:128, 523, 592`). Solver stages follow
(`build.py:132-`, `277-327`). `place/` writes only `data/place` and is not in the build (`build.py:57-59`).

## Steps: placed sheet to the website

15. **Old district read**, one of two readers by series (`districts/read.py:124-149`), into
    `data/work/<S>/districts_raw.parquet` (`assemble.py:731-750`). Both use the paid vision model through
    `llm.ask_json`, from the cache where possible.
    - Reader A, 1921-1948 (`series.py:20-21`): matches legend patterns (`pattern.py:218, 533`).
    - Reader B, 1960 on: reads printed labels and assigns them to regions (`labels.py:313-371`,
      `regionread.py:167-201`).
    - `inputs/<S>/label_fixes.csv` is applied to the reads (`labels.py:272-321`).
16. **Solver chain** (`build.py:124-252`; other series `277-326`): page, lots, prints (saved answers by cache key, no
    live calls), text detector, labels, walls, solve. Output `data/solver[/<S>]/solve/runs/final.npz`.
17. **Which codes are published:** `SOLVED` (`districts/solved.py:52`). For those four, `solver-publish`
    (`build.py:337-367`, `solved.py:303-327`): each lot takes the solve code covering most of its area, or the
    nearest. Others publish the saved read (`assemble.py:676-684`).
18. **After the read** (`assemble.publish`, `assemble.py:583-632`), in order: unzoned block 9900 before 1969 blanked
    (`:353, 356`); `inputs/<S>/overrides.csv` (`:287-327`; readers' corrections arrive only through this file,
    `districts/corrections.py:1-16`); heights joined and height overrides; a category per code from
    `docs/research/zoning-districts.csv` (`:368`); the parks rule (`:471-511`); lot notes (`:444`). Writes
    `out/<S>/districts/{parcels,districts}.fgb`, `stats.json`. "today" is DataSF's zoning (`:254`).
19. **Tiles.** Paper layer `out/<S>/<S>-paper.pmtiles` (`stitch.publish_layer`, `stitch.py:290-315`). A transparent
    `<S>.pmtiles` (`cli.py:261`) and the review page's district tiles (`assemble.py:638`); the site loads neither.
20. **Shared archive** (`districts/shared.py:322`; stage `shared`, frozen, `build.py:270`): every zoning series'
    `parcels.fgb` plus today into `out/shared/districts-<hash>.pmtiles`, table, cards, and `districts.json`.
21. **Ship** (`ship.py:399`): DVC data and cached answers to Blob. A merge gate, not what the site reads.
22. **Release** (`release.py:137`): GIS downloads (`downloads/__init__.py:63, 75`); `publish-tiles.mjs` uploads each
    era's `stats.json` and the shared archive (`site/scripts/publish-tiles.mjs:110-118`); `publish-downloads.mjs`; a
    PR changing `site/lib/published.json`.
23. **The site loads:** eras (`site/lib/eras.ts:13-29`); scans `<S>/<S>-paper.pmtiles` (`site/lib/tiles.ts:25`,
    `site/components/StoryMap.tsx:153`); districts via `shared/districts.json` (`site/lib/shared.ts:40, 67`;
    `StoryMap.tsx:428`); basemap `ref/blocks.pmtiles` (`StoryMap.tsx:514`).

## Where the code differs by series, year or sheet

- `pages.py:145-153`: 1948 = JPG photos ("aligned" over "originals", two-page photos cropped `:66-84, 326-363`);
  1960 = aligned PDFs only (`:87`); "1980 Plus" names its series from each file (`:95-131`); multi-page PDFs become
  `-p01`, `-p02`... (`:53-57`).
- `runner.py:229-243, 258`: the owner's QGIS `.points` files (in `data/raw`) are a fallback placement for 1948 and
  1960 only.
- `sheetwarp/run.py:32, 50-53`: 2000 sheets p09 and p10 always get the "street edges and later blocks" fit.
- `sheet.py:82-88`, `districts/read.py:39-42`: each sheet is fitted to the lots of its series' year.
- `series.py:20-27`: reader A or B; use, height or skip role. `read.py:132`.
- `assemble.py:701-727`: special-use series refused; height reads go to the zoning series; SOLVED series not
  published by the read.
- `solved.py:323`: strict code spelling for 2000 only. `build.py:318-320, 346`.
- `corrections.py:15-16` and `labels.py:554-564`: 1996-2000 and 2000-digital are "twins" and share lines, fixes and
  corrections.
- `solver/paths.py:39, 70-72, 77-85`: which series have solver stages; fixed train/test sheet lists for the text
  detector.

## Hand inputs (counts are data rows or files)

| Hand input | Series (count) | What it decides | Changes the published map? | Read at |
|---|---|---|---|---|
| `overrides.csv` | 1960 (4170), 1964 (7233), 1968 (6716), 1972 (7599), 1975 (15164), 1980 (6), 1980-1990 (6), 1990-1996 (7), 1996-2000 (7), 2000 (5) | a lot's or block's zoning code, at confidence 1 | yes | `districts/assemble.py:289-327` |
| `label_fixes.csv` | 1960 (1), 1964 (1), 1980-1990 (3), 1996-2000 (11), 2000 (19) | corrects or moves a read district label | yes | `districts/labels.py:272-322` |
| `seeds/*.json` | 1921 (4), 1935 (1), 1960 (2), 1964 (1), 1968 (3), 1972 (4), 1975 (3), 1980 (1), 1980-1990-height (2), 1990-1996-su (1), 1996-2000-su (2) | a pinned rough placement | yes | `runner.py:561-575` |
| `reviews/*.json` | 1921 (1), 1929 (1), 1935 (1), 1948 (2) | a hand-fitted placement replaces the automatic one | yes | `runner.py:318-324` |
| `.points` files in `data/raw` | 1948, 1960 | the owner's control points, as a fallback | yes | `runner.py:230-243` |
| `pages/*.json` | 1990-1996-zoning (1) | patch over `page.json` (notes, legend, north arrow) | yes (masking) | `inputs.py:45, 76-79` |
| `merged-page/2000-digital-zoning.json` | 2000 (13 sheets) | cut boxes picked by eye | yes (solver page) | `solver/page.py:43-49` |
| `parks.csv` | 128 parks | which lots are parks, since when | yes | `districts/assemble.py:386, 471` |
| `park_maps.csv` | 442 rows (generated, `parks.py:154`) | first map showing each park | yes | `districts/assemble.py:399-419` |
| `districts/legends.json` (in code) | 1948 sheet 1; 1921 20180102094142210 | hand-measured legend swatch boxes | yes when used | `districts/pattern.py:64, 119, 221` |
| `hand-labels-2000/label_fixes.csv` | 2000 (329) | the owner's labels and leader moves; teach the label placement | training (not confirmed it never reaches output) | `solver/placement.py:57-63` |
| `zoning-2000/table-corrections.csv` | 242 groups | by-eye fixes to the April 2000 table | scoring only | `solver/table.py:85-95` |
| `code-check-2000/` | 743 of 1,648 answered | the owner's answers on code-reading cases | training, checking | `solver/codereader/labels.py:61` |
| `district_cases.csv` | 41 | known-wrong lots | checking only | `districts/check.py:32` |
| `page_kinds.csv` | 428 pages | which pages are maps | frame finder only | `frame/data.py:24, 106-116` |
| `frame-labels/`, `frame-labels-test/` | 52, 22 files | hand-drawn map outlines | training, testing | `frame/data.py:22-23` |
| `label_scale.json` | 22 series, all 1.0 | label-reading scale | indirectly | `config.py:88-101` |
| `2000-digital-zoning/crossing_marks.csv` | 60 | street crossings marked by eye | checking only | `place/measures.py:1289` |

Hand decisions in code: `districts/categories.py:12-30` (zone-to-category table, some "unverified");
`districts/rules.py:36-60` (code spelling tables); the twin rule above.

## Hard cut-offs, by stage

(a) picked, (b) owner's rule per a comment, (c) measured or fitted.

- **Page classification.** Frame = largest contour over 40% of the page filling 90% of its rectangle
  (`pages.py:206-209`). (a)
- **Label reading** (`reading.py`). Tile read only if 0.5% is gray below 170 (`:15-16, 196`); duplicates merged within
  40 px (`:17, 229`); scale = smallest with recall 0.95 (`:255`). (a)
- **Rough placement** (`anchors.py`). Inlier within 150 ft, at least 6 (`:129-130, 147, 188`); street names pair
  within 400 px (`:38, 99`); scale within the hint ÷1.5 to ×1.5, else 0.3-10 ft/px (`:42-44`); street snap 300→60 ft,
  at least 8 labels, skipped with 10+ block inliers (`:45-47, 264`). (a)
- **Block tracing** (`linework.py`). Corner used if quality ≥ 0.5 (`:147, 854`; the ramps are measured, the cut is
  picked); "photo" if over 30% gray 200-245 (`:100, 209`); street width = 75th percentile of block gaps (`:709`),
  default 25 px; about 35 more pixel constants tuned on 21-34 px streets (`:47-148`).
- **Corner matching** (`refine.py`). Radius 120→60→30→15 ft (`:279`); reject beyond median + 3 MAD, MAD floor 0.5 ft
  (`:125-127, 194`); vote: 5 ft bins, "ambiguous" when a second peak ≥ 0.8 of the top with the dip below 0.5
  (`:133-138`); step when the fit moves under 1 ft. (a)
- **Real change.** Corner over 6 ft off (`config.py:17`, `refine.py:430`); coherence 4 ft, clusters of 3+ (`:431`);
  counterparts within 60 ft, linked within 600 ft (`:140-141`). (a)
- **Pass rule** (`score.py`). Median ≤ 7 ft, p95 ≤ 15 ft, × max(1, ft_per_px/2.7) (`config.py:24-30`,
  `score.py:193`). (b) Misplaced: inliers under 5%, or label agreement under 0.2 over 20+ labels with inliers under
  15% (`config.py:42-46`). Real change over 15% fails; under 40 corners fails (`:47`, `score.py:217`). (a)
- **Sheet warp** (`sheetwarp/`). Ink = gray below 128 (`sheet.py:73`); block line no wider than the 75th-percentile
  half-width of traced blocks (`sheet.py:107`, hard at `targets.py:135`); direction within 20° (`targets.py:128`);
  first correction: "held" within 1 px (`first.py:48`), corners 15-60 ft (`:93`), fixed weights (`:21`); choice:
  probabilistic only if its share within 1 px ≥ the first's and no fold (`scores.py:47`); floors on fitted spreads
  (`probabilistic.py:228, 253-255`). (a)
- **Old district reader (1921-1975, heights).** No code from a sheet when open to the page edge and the nearest label
  is over 2500 ft (`districts/labels.py:117`); inherit a neighbour's code only at a 1.25× margin (`:67`); vision
  answers under 0.5 confidence dropped (`regionread.py:36`); a sheet reads a lot at 50% cover (`sampling.py:13`);
  winner-take-all by area. (a) **[unchecked]:** district-line stroke ≥ 1.6× thin + 2 px (`labels.py:46-47`); bridges
  80% on ink (`:97`); gap cone 120 px / 35° (`:50-54`); label snap 30 / 80 px (`:59-60`); about 12 more.
- **Solver (1980-2000).** Ink below 128 (`solver/grid.py:15`); unread pair odds 10 (`city.py:13, 23`); lots join where
  wall odds ≤ 0 (`placement.py:115`); label reach 500 ft, link windows 40 ft / 60 ft / 3 px (`:40-43`); hand moves
  teach within 40 px (`:44-45`). (a) **[unchecked]:** far-side search 100→3200 ft (`streetside.py:45`); IoU 0.3
  (`prints.py:65`); closing 512 / 250 ft (`wallevidence.py:75-76`); energy weights all 1.0 (`solve.py:72`). Publish:
  largest overlap (`districts/solved.py:274`). About 30 more.
- **Parks.** 50% of the lot in the outline (`parks.py:36`); 50% for earlier maps (`assemble.py:448`, unchecked);
  once public, public on every later map (`parks.py:16`, (b)).
- **Stitching.** Draw order by pass, then held-out p50 (`stitch.py:60`); footprint closing 41 px; rule erasing 60 /
  150 / 401 / 10 px (`warp.py:87-95`); overlap 25 ft, backing gap 70 px (`stitch.py:43-47`). (a)
- **`place/` (new on this branch).** Ink yes/no at `p_ink > 0.5` (`place/inputs.py:165`); refuse when over 50% of
  block reads are misread (`start.py:865`, picked; it wrongly refused both 1921 test sheets on 2026-11-23); 3 vote
  modes refined (`start.py:60`). **[unchecked]:** fine fit ink below 128 (`finefit.py:162`).

## Where probabilities are learned or measured

- Linework: Otsu ink threshold (`linework.py:189`); corner-quality ramps from held-out error (`:832`).
- Sheet warp: printed / not-printed mixture with fitted share and spread (`probabilistic.py:219-243, 314`);
  control-point mixture (`:247-258`); two-group stroke widths giving a thin-line weight per pixel (`:112-149`);
  stretch prior from the measured spread (`:95-104`).
- Score: held-out refits (`score.py:112`).
- Solver: trust per reading (`trust.py:207`); calibrated top-reading chance (`energy.py:12`); wall odds
  (`walls.py:166`); label placement (`placement.py:198`); lot-size evidence (`lotsize.py:38`); side rates
  (`streetside.py:118`); the trained text detector (`textnet`); a posterior published (`districts/solved.py:180`).
- District reader: thin width measured per sheet (`labels.py:400-412`); the model's confidences are not calibrated.

## Not verified

- Whether the current `out/` data and the live `published.json` were built from exactly these stages.
- Whether `hand-labels-2000/label_fixes.csv` reaches published output.
- Whether `legends.json` entries are forced.
- Every **[unchecked]** line.
