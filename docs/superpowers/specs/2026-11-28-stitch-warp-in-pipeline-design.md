# Stitch, then warp once: the placement as pipeline stages (design, 2026-11-28)

This design turns the spike folders into `sfzmaps` stages. Paths are relative to `pipeline/` unless they start with
`docs/` or `.superpowers/`; `spike:` means `pipeline/scripts/spikes/`. Revised the same day with a builder check's
findings and the coordinator's rulings.

## As built (2026-12-01)

What the code does now, where it differs from the design below.

- **The rough start.** Each sheet's kept frame (its frame cut) is laid on its section's box (`inputs/districts.csv`)
  at one of its series' shared sizes (the size groups found on the sheets' first answers, `rough.size_groups`) and at
  its known turn: its way up (`inputs/page_kinds.csv`) plus its box's print turn (`inputs/print_turns.csv`). The
  street-crossing matching then looks only near that start (`fingerprint.local_vote`, weighed by the spread measured
  from two hand-read corners per sheet in `inputs/sheet_anchors.csv`; then the trimmed crossing fit and the
  eigenvector match). There is no whole-city search: the candidate search and the series' agree pick described below
  were replaced, and removed before merge.
- **The ties.** Each seam has its own pairing (`2026-11-30-seam-pairing-design.md`), not the 4-broad window.
- **Switched series.** 1921, 1929, 1935 and 1948 (`place.switch.SWITCHED`).
- **The whole's resolution.** Every switched series' stitched whole is warped at the resolution of 1921's whole, by
  that whole's own rule (`switch.WHOLE_FT_SERIES`; `stage.whole_resolution`: `whole.frame_ft` over 1921's rough
  starts, computed when the stage runs). At a scan's own resolution the whole of 1929, 1935 or 1948 needs about
  97 GB against the machine's 64 GB. 1921's own whole is placed as before.
- **Built and not built.** Built: Phase 1 (the 1921 map from stages) and Phase 2 (the readers follow the switch). Not
  built: Phase 4 (the numbers: the inherited numbers stay, tagged `# inherited:` and listed in
  `tests/test_place_constants.py`) and Phase 5 (the ledger items: per-crossing noise, local maxima of F, near-zero
  weight). Phase 3 (Bayview, cause first) was not built either: its cause tests were not run, and the search whose
  wrong Bayview pick they were to explain was replaced by the start from what is known (above).
- **Removed before merge.** The first attempt (its measures, report and settings, and its start apart from its
  `Similarity`, now `place/similarity.py`), the `place measure`, `compare`, `marks-check`, `start`, `fine`, `warped`,
  `report` and `m0` commands, the trial argument `--whole-ft-per-px`, the spikes and the plans.

## Part 1, for the owner

### What this builds
`sfzmaps build` will place a series' sheets the way you approved for 1921, in this order:
- cut each sheet's frame, then find the streets and their crossings;
- make a rough placement of each sheet from its street pattern and its district;
- pair the crossings that overlapping sheets both printed, and fit all the sheets to each other at once;
- draw the stitched series as one image and run the existing warp on it once, against today's block lines;
- write each sheet's final placement where the pipeline already keeps placements.

Only 1921 is switched on. Every other series keeps what the build does for it today until you have looked at it.
The published 1921 paper layer then shows the new placement.

### What you will be shown, and when
1. **1921 made by the pipeline.** The whole series warped onto today's map, with today's block outlines bold on top.
   Close-ups of Glen Park, Market Street, downtown, Bayview and Lake Merced, each with the placement you approved
   beside the pipeline's. Where the two differ, the caption names the input that changed (see call 7).
2. **The published 1921 paper layer, rebuilt from it.** You can look at it on the site run locally, and in pictures
   of the same places with today's published 1921 beside the new one.
3. **Bayview** (the Hunters Point sheet, up to half a block off). A picture of each test of what causes it, then the
   cause, then we talk about the fix. Nothing is fixed on a guess.
4. **The hand-picked numbers, replaced group by group.** For each group: 1921 before and after where something
   moved, and the same check on the 2000 map.
5. **The stitch's last open items**, with pictures wherever a sheet moved. These are reading noise counted per
   crossing, several stitches that fit about equally well, and a sheet resting on almost no shared crossings.
6. **The finished branch.** The spike folders are gone, and 1921 is rebuilt from a fresh checkout and pictured again.

### Calls made on your behalf
Each can be overruled. "Coordinator" marks the session coordinator's calls; the rest are mine.
1. *(Coordinator)* The new stage writes exactly the files the warp writes today, so nothing that reads a placement
   changes. The alternative is a new kind of placement file, which means changing about 20 readers.
2. *(Coordinator)* A sheet that shares no crossing with a neighbour keeps its own rough placement and still goes
   through the warp. Today the stitch stops with an error instead.
3. *(Coordinator)* The new stopping rule ("halve the blur down to the printed line's width") reaches the warp only
   from the new stage, so every other series keeps today's rule and results. Changing the warp's code makes the next
   full build refit every sheet once. The results should come out identical, and step 1 checks that on the 2000 map.
   If they don't, I stop and ask you before anything built on the 2000 warp is rebuilt.
4. *(Coordinator)* One step of the street reading (turning the street skeleton into a street graph) is rewritten
   with libraries the pipeline already has. A check shows it finds the same crossings as the spike did. I rejected
   adding the skan library because a new library changes the lock file every stage depends on. That would force
   the whole 2000 solver chain to rerun, its trainings included.
5. *(Coordinator)* Two trained models are kept as recorded, the way the DataSF data is kept: the frame cutter and the
   street finder. Retraining either one is a deliberate step, never part of a build. If a page anywhere changes so
   that the frame cutter's model no longer matches, the build stops and says so; 1921's cuts never move silently.
   The allowances for street crossings and for stretch are learned from the 2000 map's current warp.
6. *(Coordinator)* The stitched image is measured before the warp runs. A series too big for this machine is
   refused, with a message that says what to do. Warping in overlapping pieces gets built with the first series that
   needs it (likely 1929), not in this pull request.
7. The crossing allowances are measured on the 2000 map only. The run you approved took one of those numbers from
   1921's Section 12, which goes against your rule that 1921 is only for looking. So the pipeline's 1921 may differ a
   little from the one you approved. Picture 1 shows both.
8. The switch is a short list in the code of the series that use the new placement. For now that is just 1921.
   Each later series is switched in its own pull request, after you have looked at it.
9. Duplicate scans get no placement (your rule). So the solver's own work for 1921 lays 14 sheets, not 16.
10. Where two sheets overlap on the paper layer, the old pipeline's pass or fail still decides which one is drawn
    on top. This affects only what shows in the overlap, never where a sheet lands.
11. Past the area the warp was fitted on, a sheet's paper moves along with the nearest fitted edge, so no step ever
    appears in a sheet. Later (in step 4) the warp is fitted over all the kept paper, and its own rules decide there.

### When you schedule the full rebuild
- Every sheet is refitted once (identical results expected, so the solver has nothing to redo); each series is
  re-tiled at its next republish (same tiles); 1921's paper changes, its colours only as you answer question 1.

### Questions only you can answer
1. **Answered 2026-11-28: (a).** Publish the new 1921 paper with today's colours; the colours stay as read through
   the old placement until a reader with no model output replaces them.
   1921's published zoning colours come from showing pieces of the warped scan to the vision model; the answers
   are saved per piece. With the new placement every piece changes, so they can't be read again for free or without
   new model output. Until a reader that uses no model replaces them, which do you want?
   (a) Publish the new 1921 paper with today's colours. Those were read through the old placement, so near some
       borders they disagree with the paper.
   (b) Keep 1921's published paper on the old placement as well, until the colours can move with it.
   (c) Pay for one new read through the new placement. That puts new model output in the pipeline, against your
       rule.
2. Are the 1921 districts recorded for each sheet right? I recorded them by eye from the scans on 11-27, and they
   steer the rough placement.

### Approaches considered for the overall shape
- **A (taken).** Per switched series: streets, then place and warp, then publish, writing the warp's existing files.
  Readers stay unchanged; a series refits whole when any sheet's input changes (inherent in fitting all at once).
- **B.** One stage per step: everything after the streets is one unit per series anyway, so nothing is saved.
- **C.** A new placement file kind: about 20 readers change, with the old path kept beside it.

---------------------------------------------------------------------------------------------------------------------

## Part 2, for the planner

### 1. Intent
The owner: "You need to make this part of the pipeline. This pull request is to fix this [placement] process. These
are not isolated spikes. This is fixing the pipeline."

The approved method must run in `sfzmaps build` as the one placement process for every map. It is switched on for
1921 only, and the published 1921 map reads it.
- Approved design: `docs/superpowers/specs/2026-11-28-stitch-first-spike-design.md`, calls 1-9. Ignore its
  "Results" section: its score comparisons are mislabelled, and the owner judges Lake Merced correct.
- Approved code: `spike:stitch-first-2026-11-28/`, `spike:street-fingerprint-2026-11-27/`,
  `spike:warp-from-fingerprint-2026-11-28/` and `spike:corner-placement-2026-11-25/`.

### 2. Goals, non-goals, anti-goals
Goals:
- Stages that run the method for any series in `SWITCHED`, with 1921 the only one in it.
- Per-sheet outputs in today's `data/warp/<S>/<sheet>/` format, with no step inside any sheet.
- The 1921 paper and ink tiles built from those outputs.
- A plain refusal wherever the method cannot run.
- Every typed number on the stage path audited.
- The spikes removed from the branch.

Non-goals:
- Switching any other series.
- Warping in pieces.
- Seam evidence for thin overlaps (spike Task 3).
- 1921's district reading (it waits on Question 1).
- A pass rule for the new placement.

Anti-goals:
- A per-series method or fallback.
- A second fine-fitting machinery beside the warp. The not-adopted `spike:spread-from-keypoints-2026-11-28/` is one.
- LLM output, a paid call, a new third-party library, a GPL-family dependency.
- A stage that reads a spike's output.
- Any change to an unswitched series' outputs.
- Score tables offered as evidence.
- A Bayview fix made before its cause is shown.

### 3. Constraints
- **Evidence.** Everything measured, ideally as probabilities: likelihoods, not cut-offs.
- **Where numbers come from.** The page itself, the 2000 map, or named training sheets. 1921 is for looking at
  results only.
- **Judging.** By eye: the scan warped onto today's map, today's lines bold on top. Pictures under 8,000 px a side,
  blocks shaded, outlines bright and thick.
- **Cost and data.** $0. Never commit `data/`. Hand-made inputs live in `inputs/`.
- **GPU.** One GPU process at a time: an exclusive turn, `gpu.gpu_turn(True, ...)` (gpu.py:1-12).
- **Builds.** The owner batches full rebuilds; this work runs targeted stages only. No commits while a build runs: a
  running build refuses to record once HEAD moves (build.py:842-847), so check with `pgrep` first.
- **`dvc.yaml`** is generated (`sfzmaps build --write-dvc-yaml`, build.py:493-510). Commit `dvc.lock` after a build.
- **The pull request** holds only work performed and used. Experiments go to `placement-experiments-archive`.

### 4. Facts the design rests on, and corrections to the integration map
These were checked in the code, against `data/place/pipeline-integration/recon.md`.

**The finder's training and the 1921 placement.** For 1921 the dependency on `data/warp/1921` is not through lot
labels: `inputs/find/label_sources.csv` gives 1921 no `lots`.
- It goes through three things instead: the print sizes (`find/data.py:145-175`), the scale of the hand crops, and
  the reserved ground (`find/data.py:72-95`; `lotlabels.placement`, `which="warp"`, `find/lotlabels.py:45`).
- The lot-labelled training sheets are 2000 p01, p05, p07 and p11; 2000-height p07; 2000-su p10; and 1980-1990-zoning
  p07 (`data/find/runs/all-pieces/log.json`).

**The frame cutter's model is tied to every series' page list.**
- The reducer is fitted over every map page in `data/work` (`frame/run.py:229-232`; `frame/data.py:116-124`).
- `model_stale` compares that page list, the training labels and `reducer.npz`'s sha256 (`frame/run.py:556-601`).
- `predict_all` predicts every map page of every series, extracting missing features on the device
  (`frame/run.py:750-774`).

**1921's district read cannot move at $0.** Reader A (`districts/series.py:17-18`) crops `data/work`'s `warped.tif`
(`pattern.py:574`) and keys each tile by its pixels (`pattern.py:503`). A miss asks the vision model
(`pattern.py:533`). With a new placement every key misses, and a $0 stage fails (build.py:597-599).

**What a code change stales.**
- `cli.py`, `stitch.py` and `manifest.py` changes stale only old-style stages (`_code_deps`, build.py:435-437, 457),
  including the frozen edition stages. Those are harmless because they never run.
- A command stage's code deps are its import closure (build.py:440-447), and no module imports `cli`.
- `uv.lock` and `pyproject.toml` are deps of every stage (build.py:447, 457). That is why no library is added (call 4).

**Where the allowance numbers came from.** The table came from 2000 p08 (cell median 41.86 ft, against Section 12's
40.54). Only `extra` (0.304, against p08's 0.267) came from 1921 Section 12. Both are measured against #76's trial
placements (`place_sheet.py:38-50`; `allowances.py:24-26`).

**The stage error check.** `run_stage`'s check covers no sheet of a warp or command stage, because their
`st.series` is empty (build.py:604).

**The refit is already owed.** This branch already changes `sheetwarp/probabilistic.py` against `main`, and that file
is in every sheet's freshness record (`sheetwarp/run.py:66-68, 87-95`).

**The spike's warp of the whole used `place/finefit.py`'s wrapper.** It used `PlacedSheet` (finefit.py:137-213),
`fine_inputs` (finefit.py:242-260, with no control points) and the c2 copy (`stoprule.py:178`); it did not use
`sheetwarp.run.fit_sheet`. That wrapper is "the existing warp" for the new path (*my call*: it is what was approved,
and `fit_sheet` needs control points that the new placement does not have).

**1921's district entries.** In `inputs/page_kinds.csv` they carry `district_checked` = "claude 2026-11-27, by eye
from the scan". The assistant recorded them by eye; the owner has not checked them (Question 2). They steer the rough
start.

**Confirmed as the map states them.**
- The warp stage (build.py:128-129, 457-459, 484-485, 524-525) and its per-sheet files (`sheetwarp/run.py:125-153`,
  `apply.py:48-66`).
- `Correction` is 0 outside its grid (`transform.py:100-105`, `mode="constant"`), and the fit is affine-only below
  10 GCPs (`transform.py:66-67, 197`).
- The stitch refuses a sheet with no tie (`spike:stitch-first-2026-11-28/stitch.py:333-341`) and also through
  `_unplaceable` (`stitch.py:339, 344-361`). The per-group pin is `stitch.py:273-281`.
- The memory rule is `whole.py:155-164`.
- skan, numba, llvmlite and matplotlib are absent from `uv.lock`.

### 5. Item 1: the stage chain
Options weighed:
- (a) One stage per step. Rejected: the joint fit makes everything after the crossings one unit per series.
- (b) One stage per series. Rejected: a change to the stitch or warp code would rerun the finder's exclusive GPU
  reads for nothing.
- (c) Taken: split where the inputs really differ.

All the stages below exist only when `SWITCHED` is non-empty. That includes the shared stages `frame-model`,
`find-model`, `frame`, `streets-2000-digital-zoning` and `place-reference`. With `SWITCHED` empty, `stages()` is
today's table exactly. S' ranges over `SWITCHED` plus the training series (2000-digital-zoning).

| Stage | Kind | Runs | Reads | Writes | Upstream | GPU |
|---|---|---|---|---|---|---|
| `frame-model` | frozen, no deps, special-cased in `stage_deps`/`stage_outs` like `saved-reads` (build.py:101-103, 455-456, 482-483) | a check that every file `load_model`/`model_stale` needs exists (`frame/run.py:556-626`); the `saved-reads` pattern (run_stage, build.py:571-577) | (none) | `data/frame/model`, `data/frame/reducer.npz` | (none) | none |
| `find-model` | frozen, no deps, special-cased the same way | a check that `model.pt` exists | (none) | `data/find/runs/all-pieces/model.pt` | (none) | none |
| `frame` | command, `code=("sfzmaps.frame.run",)`, `cut` adds `sfzmaps.frame.look` (pictures only) | `frame --predict-only --series S' ...`. `--series` is new: it predicts only those series' pages, still checking the model against the whole page list, and refuses on a stale model (cli.py:985-988) | `data/frame/model`, `data/frame/reducer.npz`, `inputs/frame-labels`, `inputs/frame-labels-test`, `inputs/page_kinds.csv`, and every `data/work/<series>` (the model's freshness reads every series' page list) | `data/frame/<S'>`, `data/frame/features/<S'>` | `frame-model`, every edition and period stage | exclusive (cli.py:979) |
| `streets-<S'>` | command, `code=("sfzmaps.place.stage",)` | `place streets <S'>`: per non-duplicate map sheet, the finder's read (`find.wholesheet.read_sheet`), then crossings (the rewrite, §19) | `model.pt`, `data/work/<S'>`, `data/frame/<S'>`, `inputs/page_kinds.csv`, `inputs/<S'>` | `data/find/runs/all-pieces/sheets/<S'>`, `data/streets/<S'>` | `frame`, `find-model`, the series' edition or period stage | exclusive (reads) |
| `place-reference` | command, `code=("sfzmaps.place.stage",)` | `place reference`: today's crossings, allowances, stretch spread | `data/ref`, `data/streets/2000-digital-zoning`, `data/frame/2000-digital-zoning`, `data/work/2000-digital-zoning` (page shapes, place/inputs.py:192; m0.py:1278, 1286), `data/warp/2000-digital-zoning` | `data/placeref` | `refdata`, `streets-2000-digital-zoning`, `warp-2000-digital-zoning`, `period-2000-digital` | none |
| `warp-<S>` (switched) | command, `code=("sfzmaps.place.stage",)`, replaces the old-style stage of that name | `place series <S>` | `data/streets/<S>`, `data/frame/<S>`, `data/work/<S>`, `data/ref`, `data/placeref`, `inputs/page_kinds.csv`, `inputs/districts.csv`, `inputs/<S>` | `data/warp/<S>`, `data/stitch/<S>` | the series' edition stage, `refdata`, `frame`, `streets-<S>`, `place-reference` | exclusive (whole fit) |
| `publish-<S>` | command, `code=("sfzmaps.stitch", "sfzmaps.manifest", "sfzmaps.reviewpage", "sfzmaps.tiles")` | `tiles --year <S> --with-paper`: `_publish` (cli.py:267-283: ink layer, manifest, review page, `changes.wgs84.geojson`), then `stitch.publish_layer(series, paper=True)` alone. It never calls `paper --year`, which re-warps into `data/work` through the old placement (cli.py:317-327) | `data/warp/<S>`, `data/work/<S>` (score.json for draw order, changes.geojson for the review page, reviewpage.py:50), `inputs/<S>` (reviews, `manifest.status_of`, manifest.py:28-33), `data/ref` | `data/out/<S>/{<S>.pmtiles, <S>.inputs.json, <S>-paper.pmtiles, <S>-paper.inputs.json, manifest.json, review.html, changes.wgs84.geojson}` | `warp-<S>`, the edition stage, `refdata` | none |

How these sit in `build.stages()` (build.py:106-272):
- For `s in SWITCHED`, `warp-s` becomes the command stage above; otherwise it stays `Stage(f"warp-{s}", (), (),
  (owner[s], "refdata"), warp=s)`.
- The name `warp-<S>` is kept, so the downstream `f"warp-{s}"` upstreams (build.py:163, 176, 210, 303) are untouched.
- For a switched series, the frozen edition stage's `stage_outs` drops what `publish-<S>` writes. This is the
  `_period_out_files` mechanism (build.py:376-383, 486-490). The edition stage keeps `data/work/<S>` and
  `data/out/<S>/districts`.
- Its `stage_commands` must not publish if it is ever forced. Give `run` and `paper` the option they need.

Recording the frozen stages:
- `plan_run` drops frozen stages (build.py:424-425) and adds them back only as `--force` targets (build.py:427-430).
- So `frame-model` and `find-model` are recorded deliberately, by `sfzmaps build --force frame-model find-model`.
  Their commands only check that the files exist.
- The re-trimmed edition stage is re-recorded by `dvc commit edition-1921 --force`. Check how the SOLVED split was
  recorded first.
- A plain `build warp-1921` records neither.

Freshness:
- A switched series is one unit. Any input of any sheet reruns all of `warp-<S>`, which is inherent in the joint fit.
- Downstream stages compare file hashes. The builder confirms the stitch (process-pool starts,
  `stitch.py:732-753`) and the MPS fit are byte-identical from run to run on this machine.
- A page added anywhere, or new frame labels, makes `frame` refuse: the frame model is stale. The message names the
  deliberate refit (`sfzmaps frame`, then `build --force frame-model`).

GPU:
- Exclusive turns: `frame`, the finder reads, and the whole's fit.
- The old sheet warps take shared turns (cli.py:846).
- `--jobs` does not apply to the new stages.

`sfzmaps warp` (cli.py:820-854) with no series loops over every series with placed sheets (cli.py:847). It must skip
series in `SWITCHED`, and refuse one named explicitly ("<S> is placed by `place series`; run `sfzmaps build warp-<S>`").
Otherwise it would overwrite `data/warp/<S>` with the old method.

### 6. Interfaces between stages (files)
- **`data/streets/<S>/<sheet>.npz`**: what the rough start and the pairing read (`sheetdata.py:21-39`). It holds `xy`
  (n, 2) page px (x, row); `arms` (ragged, stored flat with offsets); `skeleton` (packed bits); and `h` and `w`.
  Beside it, `<sheet>.json` holds the model's and the frame cut's sha256 and the counts.
- **`data/find/runs/all-pieces/sheets/<S>/<sheet>.npz`**: as `find read` writes it (`find/wholesheet.py:45-60`).
- **`data/placeref/`**:
  - `today.npz`: today's and retired crossings with status, arms and the active centre lines, as
    `allowances.build_reference` and `sheetdata.city` make them;
  - `allowances.json`: the `table` and `extra` that the path reads from `training_numbers()`, with the training
    sheets and their truth placement (`data/warp/2000-digital-zoning/<sheet>/`);
  - `stretch.json`: `stretch_spread`, `nodes`, `per_sheet` and `source` (M0 `stretch_spread`, `m0.py:314,
    1312-1313`).
- **`data/stitch/<S>/`**, for pictures and inspection only (no stage reads it):
  - `starts.json`: similarity, candidates, agree pick and evidence;
  - `pairs.json`: the ties, overlaps and groups;
  - `stitch/fit.json` and `<sheet>.npz`: `stitched.save`'s files plus the noise model;
  - `whole/frame.json`, `page.png`, `keep.png`, `correction.npz` (frame px), and `fit.json` (stages, w, floor, memory
    need, probe).
- **`data/warp/<S>/<sheet>/`**: §7. It is written only for non-duplicate map sheets. Folders of unplaced sheets are
  removed, because the stage owns the folder.

### 7. The per-sheet file format, the continuation and the canvas
**The composite.** A sheet's page px p is placed by:
- the stitch's similarity S_k(p) plus the sheet's bend, bend_k(p), in frame ft (frame ft = world ft);
- then the frame px q = grid.base()^-1 of that;
- then the whole's placement W(q) = base(q') with q' + c(q') = q, where c is the whole's correction in frame px
  (`whole.py:167-182`).

**The continuation of c** (coordinator's call; no step may appear in a sheet).
- The whole's fitted grid covers only the box of today's block-side points plus 60 px (`targets.py:92-113`).
  Past its last node, `Correction.u` is 0 (`transform.py:104`). The spike's `SheetFinal` therefore has a jump
  wherever kept paper crosses the box edge, and the approved run had that jump too.
- Phase 1 holds c at its edge value outward: the bilinear value at the nearest point of the grid, i.e. the nodes'
  coordinates clamped, like `mode="nearest"`. So paper beyond the box moves rigidly with the nearest fitted edge.
  The result is continuous, and inside the box it equals the approved placement.
- I considered a better-founded choice: extend the fitted grid over all kept paper, so that the warp's own size and
  stretch priors (probabilistic.py:279, 285) decide the continuation. That is W21 in §13, Phase 4. It is not
  taken now because it changes the fitted nodes inside the box, so Phase 1 could not be compared with the approved
  placement.
- The clamped evaluation lives in `place/compose.py` only. `transform.Correction` keeps `mode="constant"` for every
  other reader.

**`transform.json`.**
- Content: `{"smoothing": config.TPS_SMOOTHING, "gcps": [the four page corners and S_k of each, source "auto"],
  "correction": {"file": "correction.npz"}, "placement": "stitch and whole warp"}`.
- Four GCPs give an affine-only fit (`transform.py:197`), which reproduces S_k exactly. `smoothing` cannot move a
  placement here, and `from_json` ignores the extra key (`transform.py:397-405`).

**`correction.npz`.**
- u(p0) = final.to_page(S_k(p0)) - p0, on page-px nodes from `origin` = (-pad, -pad) to past the page's last px
  plus the pad (see below), `kind` "stitch and whole warp".
- The bend is evaluated exactly at each node from the fit in memory. The spike's 50 px bend grid
  (`stitched.py:72-80`) is not used.

**Grid spacing.**
- Start at half the whole's node spacing in this sheet's page px (50 frame px is 44-87 page px on 1921). Halve until
  the largest difference between the bilinear u and the composed map, as defined above everywhere on the sheet
  (including beyond the whole's grid and across the pad), is at most 1/sqrt(12) px.
- That difference is measured at every cell centre and on a quarter-subsampled grid over the kept paper plus the
  pad.
- The halving is engineering: it trades file size only.
- Readers take `spacing` from the file (`apply.py:37`, `Correction.u`, `find/cuts.py:96-110`).

**The canvas** (finding 3; decided: grow it).
- `_resampled_by` resamples on a canvas of the page's own size (`apply.py:39-44`). The footprint is traced on the
  page's frame before resampling and carried to the world by the corrected placement (`warp.py:402, 430`). So paper
  that the composite moves past the page edge is dropped from the raster while the footprint still claims it.
- The 60 px inset (`warp.py:94`) does not protect it: it is measured from the neatline, and the page edge counts as
  interior (`warp.py:135-137`). The paper layer's inset is 4 px (`warp.py:86, 397`).
- So the safe margin varies per sheet and can be 0. A refusal threshold would be a hand-picked number.
- The change: `warp.warp_sheet` and `apply._resampled_by` take a `pad` (default 0, so today's warps are unchanged).
  The canvas is the page grown by `pad` on each side, and the GCPs are shifted by `pad` (the dense grid of an affine
  base extends exactly).
- `pad` = ceil of the largest outward shift of kept paper past the page edge, measured on the composite along each
  page edge. The per-sheet correction grid covers the padded canvas.
- `scores.json` records the per-edge largest shift and the pad.

**`warped.tif` and `warped_paper.tif`.** Made by `apply.warp_with_correction(sheet, correction, out, base=S_k,
pad=...)`. The base argument is new; today the function always uses `data/work`'s placement (`apply.py:59-61`). The
scan is `data/work`'s `page.png` with `page.json`'s mask boxes, as today.

**`scores.json`.**
- Content: `{"chosen": "stitched whole", "device", "grid_spacing_px", "grid_error_px", "edge_shift_px": {top, bottom,
  left, right}, "pad_px", "stitch": {ties, group, untied, summed weight}, "whole_warp": {stages, settled,
  floor_px}}`.
- There are no `control_miss_*` keys. Their only reader is `find/cuts.py:79`, for lot-labelled series. That is a
  problem for such a series' switch (§9).

### 8. The readers of a switched series
- `sfzmaps/place/switch.py` holds `SWITCHED = frozenset({"1921"})` and `placement_root(series)`. That returns
  `config.DATA_DIR / "warp"` for a switched series and `config.WORK_DIR` otherwise (*my call*, like
  `districts.solved.SOLVED`, solved.py:52).
- Every place the tile layer reads a sheet raster, footprint or fingerprint path takes the root from it:
  - `stitch.draw_order`'s existence check (stitch.py:55-65);
  - `footprint` (stitch.py:68-84);
  - `_cut` (stitch.py:102-117);
  - `cut_sources` (stitch.py:120-143);
  - `paper_backing` (stitch.py:146-);
  - `build_vrt`'s paper sources (stitch.py:229);
  - `layer_inputs` (stitch.py:272, 281-285), where `sha` keys paths `relative_to(placement_root(series))`, so an
    unswitched series' keys are unchanged and a `data/warp` path no longer raises;
  - `manifest.py:48` (the sheet folder, for `bounds_wgs84(d / "warped.tif")`).
- These keep reading `data/work`: `load_scores` (stitch.py:26-38, draw order and status: call 10), the review page's
  `changes.geojson` (reviewpage.py:50, the old pipeline's change overlay, shown only on the review page), and the
  district readers (`districts/sampling.py`, `pattern.py`, `labels.py:1189`, `corrections.py:178`; Question 1).
- On Question 1 (answered (a), 2026-11-28): `publish-1921` is in `stages()` as designed. The 1921 district reading
  and its saved answers are not touched: the district stages keep reading `data/work/1921` and the old placement,
  and only the paper and ink tiles (and the manifest's sheet bounds) move to the new placement.
- `solver-*-1921` already reads `data/warp/1921` (build.py:303-316). Nothing published reads it.

Side effects that cannot be avoided cheaply:
- **Every series is re-tiled once.** Editing `stitch.py` changes the code hash in every series' layer fingerprint
  (stitch.py:286), so the next republish of any series re-tiles it. The tiles come out the same; the cost is time.
  This is unavoidable: the root must be read inside `stitch.py`'s own functions, and a module the fingerprint does not
  hash still needs those edits to call it.
- **Frozen edition stages go stale.** Editing `stitch.py` and `manifest.py` stales every frozen edition stage
  (build.py:435-437). That is harmless, because they never run.

### 9. Inputs and cycles
Every input is a stage output or a file in git:
- the frame cut: `frame` / `frame-model`;
- the finder's weights and reads: `find-model` / `streets-<S>`;
- the crossings: `streets-<S>`;
- today's crossings, the allowances and the stretch: `place-reference`;
- the duplicates: `inputs/<S>/duplicate_scans.csv`;
- today's map: `data/ref`;
- the district boxes: `inputs/districts.csv` and the `district` column of `inputs/page_kinds.csv`. These were
  recorded by the assistant, not checked by the owner (Question 2), so they are a build input only once he has
  checked them.

No stage reads `data/place/**` or `data/find/trial/**`. The port drops `run_series.place`'s check against `data/warp`
(`run_series.py:124-130`) and `recover_similarities`'s comparison with the spike's own TPS (`adaptor.py:115-121`).

Cycles, and how each is broken:
- **The frame cutter and the finder.** Both are fixed upstreams, recorded and never refitted in a build (`frame-model`,
  `find-model`; the `refdata` precedent, build.py:113-115).
- **The finder's training would read `data/warp/1921`** (§4). Retraining is a deliberate step that records what it
  read. What remains: once a lot-labelled series (2000, 2000-height, 2000-su, 1980-1990-zoning) is switched, the
  finder's labels come from placements its own reads made. That switch must answer it.
- **Allowances and stretch** come from `data/warp/2000-digital-zoning`, which is unswitched and so a fixed upstream.
  What remains: when 2000 itself is switched, both would come from 2000's own output.
- **Section 12 leaves the allowance training.** Its truth would be `data/warp/1921`, which is a cycle and against the
  rule. The Phase 1 training sheet is 2000 p08, with `data/warp` as truth (call 7). Phase 4 replaces this (§13).

### 10. Item 2: memory
- **The rule.** Bytes held at once = 18 x h x w x (2 + 5 x 4) (`whole.py:51-53, 155-164`). That is 28.85 GiB for
  1921's crop, and 28.9 GB was measured (`data/place/stitch-first/whole/run_c2.log`). The host arrays (the CPU
  weights, the distance maps, the page, keep and the merge buffer) are added by their shapes. The total is compared
  with `hw.memsize` (memory is unified).
- **The check runs before `targets.fit_targets` allocates.** It refuses with a message like "warp-1929: the stitched
  whole is H x W px at F ft/px; the warp holds about N GB at once; this machine has M GB. A series this large needs
  the warp in overlapping pieces, which is not built yet (this design, §10)."
- **The device probe** (`whole_run.py:133-152`) is recorded beside it.
- **Pieces come with the first series that needs them.**
  - Deferring: no series estimated over 64 GB can be switched until then: 1929-1975, and probably 1980 (recon §10,
    inferred), and the owner must look at the seams that pieces bring.
  - Building now: code the 1921 result never runs.
- **Rejected:** a coarser frame. It fits memory but loses resolution.

### 11. Item 3: the stretch prior
- **Now.** `data/placeref/stretch.json`, measured by M0's `stretch_spread` (`m0.py:314`) on 2000's current
  corrections. The spike used 0.0092 (`adaptor.py:44`; `findings.md:28`). Port only that measurement and its sheet
  list; the list must not use `measures`, which leaves the branch.
- `finefit.fine_inputs` takes it as an argument in place of `settings.for_series` (`settings.py:65-105`).
- It is partly circular (probabilistic.py:95-104).
- **Phase 4 (W28).** Estimated per sheet in the fit, starting from 2000's value.

### 12. Untied sheets
- Remove the no-tie refusal (`stitch.py:333-337`), and leave untied sheets out of `_unplaceable` (`stitch.py:339`).
  Today `_unplaceable` marks any sheet with no tie as bad (`if not len(mine)`, `stitch.py:350-351`). It keeps
  checking tied sheets.
- An untied sheet becomes its own group, pinned to its rough start (`stitch.py:273-281`): d = 0 and no bend (with
  no ties, the bend's posterior mean is its prior's, 0). It goes into the whole and the warp like every other sheet.
- With no tie at all, `_bounds` is undefined (`stitch.py:322-323`). Skip the fit; every sheet keeps its rough start.
- `scores.json` records `untied: true`.
- A tied but rank-deficient sheet is still refused by name, until Phase 5 (§16).

### 13. Item 4: hand-picked numbers on the stage path
Sources: the audit's rows (`data/place/street-fingerprint/plan-scratch/typed-numbers-audit.md`) and W1-W31
(`docs/superpowers/specs/2026-11-28-one-step-placement-design.md` §6.1).
- A replacement in the warp enters as an argument used by the new stage only, with today's value as the default.
- Each replacement is shown on 1921 and checked on 2000 and the training sheets.
- "Engineering" means a stop or storage setting whose reaching is recorded and fails the stage.

| Order | Group (where) | Rows | Moves a placement | Replacement |
|---|---|---|---|---|
| 1 | Matcher and pairing: disc 4 x broad, agreement cut 3 sqrt2 core, `cvec` measured for another question, `DISC_BROADS = 4` (`eigen.py:30-44`, `pairs.py:38`) | 27, 28, 30, 87 | yes: decides which ties exist | Carry every candidate inside the chance density's support, with its posterior weight (a soft pairing). Keep only the Gaussian agreement (row 29). Take spreads from `allowances.fit_pairs` (row 30). The chance area is today's crossing density at the place. |
| 1 | Training sheets and "the larger of two" (`allowances.py:26`, `place_sheet.py:47-50`), the band choice (`run_series.py:144-145`), real > 0.5 | 33, 34, 6, 37 | yes | One pooled likelihood fit over the 2000 sheets the finder did not train on by lot labels (p02, p04, p06, p08, p12, p13; p09 and p10 left out for their street-edge special case), with `data/warp` as truth. Spreads become functions of r. Crossings are weighted by their chance of being real. |
| 1 | Table construction (`direct.py`): bins, codes per band, MAX_CODES, at least 20, CODE_M, BOOT, bands, EM starts | 38-46 | yes | These go with the pooled fit. Counts are engineering, each shown not to change the fit beyond its own bootstrap interval. |
| 2 | Rough-start candidates: `CANDIDATES = 3`, `SPIKES = 4`, at least 4 matches | 3, 4, 5 | yes: Bayview's start is candidate 4 of 12 | Carry every proposal, scored by the step-3 match likelihood; the agree pick takes the posterior over all of them. Counts become compute settings, with recall measured on the training sheets. No minimum match count. |
| 2 | Spectrum and vote internals, `tol` | 8, 11-26 | yes, through the proposals | They only propose, so each becomes a compute setting with measured recall. BIN_FT is re-measured at finer steps. |
| 2 | Agree scale guide G, chosen on 1921 with today's placements (`agree.py:52-59`) | 81 | yes | Re-choose among the six quantities on 2000 and the training series. |
| 3 | Warp ink: grey < 128 (`finefit.py:162`; `sheet.py:73`) | W24 | yes | The page's two-tone fit (`place/inputs.ink_probability`). |
| 3 | Warp eps/255 (probabilistic.py:272) | W8 | yes | The page's own chance density of ink per direction. |
| 3 | Warp sigma floor 0.5 px (probabilistic.py:228) | W6 | yes | 1/sqrt(12) px. |
| 3 | Warp: 18 directions, 20 degree window (`targets.py:13, 128`) | W18 | yes | An axial von Mises, with kappa and its share measured on 2000 (M0 `direction_spread`); 36 directions checked against 18. |
| 3 | Warp W20, W9, W21, W25 | W20, W9, W21, W25 | yes | W20: weight points by 2 ft over the ink noise correlation length. W9: the start's error measured on 2000. W21: the grid covers all kept paper (it also replaces the continuation of §7). W25 (the Presidio): no principled replacement named; it stays as a listed special case unless the "replaced streets" likelihood (§15) is adopted. |
| 3 | Warp W11, W14, W19, W3, W5, W7, W17 | as named | possibly | The one-step design's sensitivity checks. Kept as engineering if nothing changes; otherwise reported before any change. |
| 4 | Stretch 0.0092 (`finefit.py:255`) | W28 | yes | §11. |
| 5 | Resolutions: bend grid; composed grid; warp grid 50 px (probabilistic.py:36) | W2 | warp: yes | The bend grid is gone and the composed grid is measured (§7). Warp: priors per foot, then 25 px against 50. |
| 5 | Frame resolution FRAME_FT (`whole.py:83-85`); bilinear decimation | whole | yes | Area-average when decimating. For FRAME_FT itself, no principled value fits memory without pieces; it stays a computed choice, stated as such. |
| 6 | Today's crossings: log offsets +0.01 and +1.0 ft, SAMPLE_FT 10 | 49, 50 | slightly | No principled value named. A sensitivity check is reported. |
| 6 | Scan crossings: p > 0.5, factors 1, 20 rounds, DIST_L2 5 | 52, 54-56, 58 | yes | p > 0.5 is the Bayes decision if the finder is calibrated: check calibration on held-out crops and calibrate if needed. The factor of 1 is the street's measured width: justify it or replace it with a likelihood. The rest are engineering. |
| 7 | Stitch EM_REL, EM_ROUNDS, L-BFGS, rank tolerance, starts; MAX_ITER, MAX_ROUNDS; ITERS, threads, inverse steps; agree stops | 31, 32, 77-79, W1, W16, W29 | no | Engineering. The starts move to ledger item 2. |
| display | picture sizes, colours, widths | display | no | Listed in the picture command. |
| input | district boxes | 91 | yes | A hand-made input, but recorded by the assistant. It becomes a build input after the owner's check (Question 2). |

Work is not done until every row is replaced, or justified next to the number in the code.

### 14. The c2 stopping rule
- `probabilistic_correction(..., stop_when_settled=True, schedule=None)` (probabilistic.py:159-170). `None` keeps
  today's loop exactly (probabilistic.py:290-324).
- `ThinLineFloor(w)` is the port of `stoprule.C2` (stoprule.py:103-131):
  - start at max(SW/2, sigma) and halve;
  - the last stage runs at w/sqrt(12);
  - never stop because s <= sigma;
  - w comes from the same `stroke_width_groups` call as `block_line_weights` (probabilistic.py:141).
- The p09/p10 path (`sheetwarp/run.py:47-50`) never passes a schedule.
- **The gate.**
  - Refit 2000 p07, p08 and one 1929 sheet with `sheetwarp.run.correct_sheet` and compare `correction.npz` byte for
    byte with today's.
  - Phase 1's targeted build of `warp-2000-digital-zoning` refits all 13 of 2000's sheets and is compared the same
    way.
  - **If any file differs: stop, keep the old `data/warp/2000-digital-zoning`, and report to the owner.** Nothing
    downstream of 2000 (`place-reference`, the solver chain, the four solved maps) is rebuilt on a changed warp
    without his word.

### 15. Item 5: Bayview (325427), cause first
What is known (`.superpowers/sdd/2026-11-28-stitch-first-spike/task-4-review.md`):
- All 152 of its ties are in the western 30-49% of the page. Its south-east is 2.6-3.9 bend lengths from any tie.
- Against its stiff start, the stitch turns it +0.199 degrees, scales it -0.70%, and moves it 128 ft at its ties and
  221 ft at the south-east corner. The far side lands 150-260 ft off, beyond the warp's first blur (44 ft).
- Warped alone from its stiff start, it is right.
- 204401, 156908 and 333266 reach as far from their ties and are fine. Why this sheet: not established.

Read `spike:spread-from-keypoints-2026-11-28/` and `data/place/spread/` first: they already tried both of the
owner's ideas, after the warp. That work is not adopted, because it is a second machinery, but its per-block
measurements are evidence for T6.

| # | Hypothesis | Cheapest test (a picture of each result) |
|---|---|---|
| T1 | The stitch's placement of the far side, not the whole's warp, is the cause | Warp 325427 alone, starting from its stitch placement. Also run the whole c2 warp with 325427 put back at its stiff start. |
| T2 | Lever arm: turn and scale from a western strip are poorly determined, and only their mean is kept | The posterior covariance of (a, b), carried to the south-east corner, against the same for the other three far-reaching sheets. |
| T3 | The flat prior lets the similarity absorb a local bend | Refit with 325427's similarity held at its stiff start; are the western leftovers still within the noise? |
| T4 | Some ties are wrong pairs, one block over | Map the tie weights and the leftover vectors; look for a subset offset by one block spacing. |
| T5 | The stiff start was off against its neighbours | Compare the stitch-minus-stiff shift at the tie centroid across all 14 sheets. |
| T6 | Paper streets, or streets replaced since 1921, leave the warp little to hold | Today's block-side points on the south-east paper, drawn over the per-sheet picture; the spread spike's REPLACED/BLANK classes there. |

The owner's ideas are weighed only after the cause is shown:
- Spreading outward from well-matched places could enter as the stitch's posterior (T2), used as the warp's
  spatially varying prior and first blur.
- Replaced streets could enter as a third, spatially coherent class in the warp's likelihood (T6).
- A third option for him: a proper prior on each sheet from its rough start's measured error. That reverses the
  approved "no sheet is held toward its own stiff start", so it is his call.

### 16. Item 6: ledger items
Kept:
- **Task 2b: noise per crossing** (Phase 5). The strict xfails move over, with `raises=AssertionError` and their
  cause asserted.
- **Local maxima of F** (Phase 5). Add weight and share starts, keep the highest F, record every maximum. Phase 1
  ports the selection as it is.
- **Near-zero weight** (Phase 5). Record each sheet's summed weight and smallest eigenvalue. The principled form is
  the proper prior of §15 if the owner agrees; it also replaces §12's pin and the rank-deficient refusal. Otherwise,
  refuse a sheet whose posterior spread exceeds its rough start's measured error, but ask him first.
- **The composition test** (Phase 1, §20).
- **The 50 px bend grid**: closed (§7).
- **Task 3 (seam windows)**: only for the 2000 switch.

Dropped with the scoring: Review Minor 3; Task 4 Minors 1, 2, 5 and 6; Task 5's findings; `hold=`. Task 4 Minor 3
(outlines half a pixel off) is fixed in the new picture command.

### 17. Item 7: order of work
Phase 3's tests touch no stage code, so they may run beside Phase 2; results are shown in phase order.

**Phase 1: the 1921 map from stages.**
1. The port, including the skeleton-graph rewrite (§19). Its equivalence check, run with skan pinned in an ad hoc
   environment, comes before anything else runs. Any difference: stop and report.
2. The c2 argument, `base=` and `pad=`.
3. `SWITCHED`, the stages, the `warp` CLI skip, and `dvc.yaml`.
4. The picture command `sfzmaps place look <S>`: each sheet's `data/warp/<S>/<sheet>/warped.tif` on today's map,
   outlines bold (a quarter of a street, 2-5 px) and placed correctly, at most 7,600 px a side, plus an overview.
5. Commit. Then `sfzmaps build --force frame-model find-model` (records them), then `sfzmaps build warp-1921`. Stale
   upstreams run with it, and `warp-2000-digital-zoning` is the §14 gate. Commit `dvc.lock`.

Phase 1 reproduction is checked two ways:
- **The code.** A script in `spike:stitch-first-2026-11-28/` feeds the ported functions the spike's own inputs.
  - Starts, ties, F and weights, and the whole page must be byte-equal.
  - The whole's correction must be byte-equal on the same device.
  - Each `transform.json` must match the approved `SheetFinal` inside the whole's grid, within the measured grid
    error plus the MPS run-to-run difference (measured by running twice). Outside the grid the two differ by design
    (§7, continuation). The difference is shown, not tested against.
  - The results go into the pull request description.
- **The stage-built map.** Its changed inputs are the frame cut, re-predicted; the finder, re-read; and the
  allowances, measured on p08 against `data/warp` as truth. First check whether the cut and the read are byte-equal
  to the spike's. Then show the approved and the stage-built maps at the five places, with captions naming the cause
  of any move over 1 px.

**Phase 2: the published 1921 readers.**
1. Add `placement_root` and `publish-1921`.
2. Trim the edition stage's outputs and re-record it.
3. Run `sfzmaps build publish-1921`.
4. Show: the local site, plus pictures of today's published map against the new one. The district colours are
   today's (Question 1, answer (a)): no district stage runs, and the saved district answers are not touched.

**Phase 3: Bayview.** T1-T6, each result as a picture. Then the cause with its evidence, then the fix agreed with
the owner.

**Phase 4: the numbers,** in the table's order, with pictures for each.

**Phase 5: the ledger items.**

**Phase 6: wrap-up.** Archive the spikes (§19), review the whole branch, audit the diff for local paths, then rebuild
1921 from a fresh clone and picture it.

### 18. Item 8: the full rebuild and ship
- **Stale and run:**
  - Every old-style `warp-<S>`, from `cli.py`, `apply.py` and `warp.py`. Inside each one every sheet refits, with
    identical outputs expected (§14's gate). The 11-14 run took 81 minutes for 357 sheets (README.md:414-415).
  - The frozen edition stages are stale and never run.
  - The new stages: `frame`, `streets-1921`, `streets-2000-digital-zoning`, `place-reference`, `warp-1921`,
    `publish-1921` (`frame-model` and `find-model` already recorded).
  - Downstream of 1921: `solver-page-1921` through `solver-solve-1921`.
  - The 2000 solver chain does not rerun: no library is added, and 2000's warp outputs are unchanged if the gate
    holds.
- **Re-tiled at their next republish:** every series, from the `stitch.py` code hash. Identical tiles; time only.
- **What the site shows differently:** 1921's paper and ink tiles and the manifest's sheet bounds. 1921's colours
  change only as Question 1 says. No other series changes.
- **Ship:** `sfzmaps ship --dry-run` first. The new objects are:
  - `data/frame` (model, reducer, the cuts and features of 1921 and 2000);
  - `model.pt` (4.8 MB);
  - the finder reads;
  - `data/streets`, `data/placeref`, `data/stitch/1921` and `data/warp/1921` (about 170 MB).
- **After merge:** `sfzmaps release` publishes 1921's archives under new paths and never overwrites a published
  `.pmtiles` in place. Merge only when the branch is up to date with `main`.

### 19. Code layout, moves and removals
New under `pipeline/src/sfzmaps/place/`:
- `switch.py`;
- `streets.py`, the crossings. It ports `streetgraph.street_crossings` with skan's skeleton-to-graph step
  (`streetgraph.py:58, 65`) rewritten on `skimage`/`scipy.ndimage`: junction and end pixels by neighbour counts,
  branches by labelling, branch length as skan measures it. `matplotlib.path` (`vote.py:18`) becomes
  `shapely.contains_xy`;
- `reference.py`;
- `start.py` (trimmed to `Similarity`) and `rough.py`;
- `pairs.py`, `stitch.py`, `stitched.py`, `whole.py`, `compose.py` (§7, with the clamped continuation);
- `stage.py`;
- `look.py`.

The skeleton-graph equivalence check:
- What it is: a script in `spike:corner-placement-2026-11-25/`, run with `uv run --with skan==0.12.2`, which
  compares the rewrite with the spike's skan path. It runs on the stage's own inputs: the finder reads `streets-1921`
  and `streets-2000-digital-zoning` write, all 14 1921 sheets and 2000 p08.
- The pass condition: crossings `xy` and `arms` must be equal on every sheet. Any difference is listed, shown, and
  reported.
- Why live and not against the spike's saved pickles: the pickles are spike outputs made from older reads, they
  leave the branch, and they are not stage outputs. The pinned live run is reproducible by anyone who has the data.
- Where it lives: with the spike, on the archive branch. Its output goes into the pull request description.
- CI instead runs synthetic tests of the rewrite (§20).

Kept from existing code:
- `finefit.py`: `PlacementTransform`, `PlacedSheet`, `fine_inputs` (taking the stretch as an argument), `Corrected`,
  `street_width_px`, `kept_paper_world`.
- `inputs.py`: `frame_cut`, `erased_page`, `duplicate_scans`, `require_sheet`, `_year_lots`, `segments`,
  `ink_probability`.
- `measures.py`'s path constants (`INK_BELOW`, `FACE_STEP_FT`, `_on_map`, `_unit_tangent`) move to the modules that
  use them.
- Changes outside `place/`: `apply.py` (`base`, `pad`), `warp.py` (`pad`), `stitch.py` and `manifest.py` (the root),
  `cli.py` (`place streets|reference|series|look`, `tiles --with-paper`, `frame --series`, and the `warp` skip),
  `build.py` (the stages), and `frame/run.py` (predicting named series).

Leaves the branch (to `placement-experiments-archive`):
- the spike folders `spike:corner-placement-2026-11-25/`, `spike:street-fingerprint-2026-11-27/`,
  `spike:warp-from-fingerprint-2026-11-28/`, `spike:stitch-first-2026-11-28/` and
  `spike:spread-from-keypoints-2026-11-28/`, with the check scripts;
- `pipeline/scripts/place_crossing_crops.py` and `inputs/2000-digital-zoning/crossing_marks.csv`;
- from `place/`: `measures.py`, `report.py`, `settings.py`, `start.find_starts`, the `finefit` `fine_from_start` /
  `load_*` / `fine_dir` / `fine_variants` / `fine_name` / `place_dir` functions, and `m0.py` except
  `stretch_spread` (`direction_spread` and the correlation length stay if Phase 4 uses them);
- the CLI's `place measure|compare|marks-check|start|fine|report|warped|m0` (cli.py:1043-1328);
- `test_place_cuts.py`, `test_place_measures.py`, `test_place_report.py`, `test_place_warped.py` and
  `test_place_m0.py` (if m0 goes), plus the removed functions' parts of `test_place_start.py` and
  `test_place_finefit.py`.

Untracked, and never in the pull request: `spike:graph-match-2026-11-26/`, `spike:street-continuity-2026-11-26/`,
and two specs. §13 cites `2026-11-28-one-step-placement-design.md`; ask the coordinator whether to commit it or
archive it.

### 20. Item 9: tests
- **Fixtures.** Synthetic, with numbers from measured sheets. The fixtures may keep the spike's 1921-measured numbers
  because no pipeline step reads a fixture (*my call*; the simpler alternative is to re-measure them on 2000).
- **Scope.** One failure kind per case. No tests of third-party libraries. Targeted test files per task; CI runs the
  suite.
- **Moved over:**
  - from `test_stitch.py`: pairs, components, overlaps, the bound never falling, synthetic recovery, and the xfails
    (§16);
  - from `test_fingerprint.py`: spectrum, vote, eigen, agree;
  - from `test_spike.py`: seeded, the allowance fits.

New tests:
1. **Composition.** A known similarity, bend and whole correction give a `transform.json` matching the exact
   composite within the measured error. A constant correction moves every point by it. A zero correction gives the
   stitch alone. A swapped order fails.
2. **Continuation.** A synthetic sheet whose kept paper runs past the whole's grid. The composed placement is
   continuous across the grid edge: no step larger than the composite's own change over one pixel inside the grid.
   Beyond the edge it moves rigidly with the edge value, and the spacing rule is met over the whole sheet, including
   beyond the grid. The same sheet built the spike's way (constant 0) has a step and fails the rule.
3. **Grid spacing.** Kinks at the whole's node spacing (4.738 frame ft/px; sheets at 2.72 and 5.39 ft/px): the chosen
   spacing meets 1/sqrt(12) px, and 50 px does not.
4. **The canvas.** A composite that pushes kept paper 80 px past one page edge. With the measured pad, the warped
   raster holds that paper, `scores.json` records the shift, and `pad=0` reproduces today's `warp_sheet` output.
5. **Untied sheets.** Three sheets, one with no shared crossing. It keeps its rough start exactly, with no bend,
   `_unplaceable` does not list it, and the other two are fitted. With no tie at all, the fit is skipped. Two groups
   are each pinned on their own. A rank-deficient tied sheet is refused by name.
6. **Memory.** A need larger than a given machine size is refused with its message, before anything is allocated.
7. **c2.** The blur sequence follows the rule. `schedule=None` is bit-identical to a frozen copy of today's loop on a
   small synthetic sheet.
8. **The stage table.** With `SWITCHED` empty, `stages()` and `dvc_yaml()` equal today's, with no `frame`,
   `frame-model`, `find-model`, `streets-*` or `place-reference`. With 1921 in it, only the new stages, `warp-1921`
   and `edition-1921`'s outputs change. `frame-model` and `find-model` have no code deps.
9. **The `warp` CLI.** With no series it skips switched series; asked for a switched series by name, it refuses.
10. **Readers.** `placement_root`. `layer_inputs` keys a switched series' files without raising, and leaves an
    unswitched series' keys unchanged. `publish` reads the switched root and writes `changes.wgs84.geojson`.
11. **The skeleton graph.** Hand-drawn skeletons with known junctions, bumps shorter and longer than the street
    width, and two junctions closer than one width: the rewrite gives the known crossings.
12. **Files.** `transform.json` loads with `from_json`. `scores.json` has its keys. Duplicate folders are removed. A
    sheet with no district row is refused, and the message names `inputs/page_kinds.csv`.

### 21. Left to the builder
- Module boundaries, tracing exactly which spike functions each port needs (pictures excluded).
- `frame --series` and `--predict-only` with features for named series only.
- The exact file list `frame-model` records (every file `load_model` and `model_stale` read).
- Recording the trimmed frozen edition stage (the SOLVED-split precedent).
- The `run`/`paper` option for a forced switched edition stage.
- The memory rule's host-side terms, checked against the probe.
- Run-to-run differences of the stitch and the MPS fit.
- How the pad interacts with the paper layer's border-rule erasing (`warp.py:396-397`). Erasing runs on the page
  before the resample, so it should be unaffected. Confirm on one sheet.
