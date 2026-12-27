# sfzmaps: georeferencing San Francisco's historic zoning maps

`sfzmaps` turns the scanned zoning maps in the Drive folder `old-planning-maps`
(1921 to 2000-digital) into georeferenced, transparent-paper overlays: one PMTiles
file per year/series, a machine-readable manifest, and a review page. Sheets that
miss the accuracy bar go to a local control-point editor for human review.

Design: `docs/superpowers/specs/2026-10-29-map-georeferencing-design.md`.
Tuning history and final results: `docs/superpowers/notes/2026-10-29-tuning.md`.

## Setup

The system tools (GDAL, poppler, uv, git, Node) are pinned in the repository's `pixi.toml` and
locked in `pixi.lock`; see [Toolchain](#toolchain). Install [pixi](https://pixi.sh) once
(`brew install pixi` on macOS), then, from the repository root:

```sh
pixi install           # the pinned tools, into .pixi/ inside the repository (no admin rights)
pixi shell             # a shell with them first on PATH (or prefix commands with `pixi run`)
cd pipeline
uv sync
uv run sfzmaps doctor  # every tool should say "pixi"
```

Page classification and label reading use the OpenAI API. Put the key in
`pipeline/.env` (git-ignored; `chmod 600`):

```
OPENAI_API_KEY=...
```

The code loads it itself. Every answer is cached on disk under
`data/cache/llm/`, so a rerun over the same pages makes no API calls. District pattern
answers are also cached per tile, so re-placing a sheet re-reads only the tiles that changed.

## Commands, in order

All commands run from `pipeline/` as `uv run sfzmaps <command>`.

| Command | What it does |
|---|---|
| `build [-j N] [--dry-run] [STAGE...]` | Rebuild whatever is stale, in parallel, at $0: see [Builds](#builds). The usual way to run the pipeline. |
| `stage NAME` | Run one build stage (what `build` and `dvc repro` call). |
| `fetch [--only FOLDER]` | Mirror the Drive tree into `data/raw/`. |
| `refdata [--force]` | Download DataSF parcels and street centerlines; build blocks, corners and intersections in `data/ref/`. Also the park outlines: DataSF's Recreation and Parks Properties and the National Park Service's land tracts in the city. |
| `parks [--out CSV] [--maps]` | The park lots `data/ref/` shows (at least half the lot inside a Rec and Park property, or an NPS tract the NPS owns outright that today's zoning calls P), with the NPS conveyance year: the candidates for `inputs/parks.csv`. |
| `run --year S` / `run --all` | Run every page of a series: classify, read labels, rough fit, extract linework, refine, classify real change, score, warp; then stitch, tile, write the manifest and review page. Fresh stages are skipped; human reviews are kept (`--force-auto` ignores them, `--force` reruns everything). `--sheet ID` and `--until STAGE` make a partial run that does not republish the series. |
| `tiles --year S [--with-paper]` | Rebuild the stitched VRT, PMTiles, manifest and review page for one series from `data/warp/<S>/` (`--with-paper` also builds `<S>-paper.pmtiles`, stage `publish-<S>`). |
| `review --year S` | Serve `data/out/` on 127.0.0.1 and open the series review page. Makes the page's districts layer (`out/<S>/districts/<S>-districts.pmtiles`) first if the series' districts changed; builds don't make it, since the site reads the shared archive. |
| `downloads [--series S ...]` | Write the public GIS downloads into `data/downloads/` (git-ignored) and its `index.json`: per edition, lot and district zips (GeoJSON, GeoPackage, Shapefile), the citywide Cloud Optimized GeoTIFF, and the per-sheet list. An item whose sources are unchanged is not rewritten, so its date stays. $0, no API calls; not a DVC stage; needs the pixi GDAL. |
| `bundle` | Write the processed files into `data/share/` as zips plus `PROCESSED.json`, for copying by hand into the Drive folder `old-planning-maps/processed/`. |
| `pull` | This commit's cache from the Blob store: its answer packs and the data its `dvc.lock` names. See [Shipping the cache](#shipping-the-cache). |
| `ship [--dry-run]` | When a branch is ready to merge: upload what its commit needs that `main` hasn't shipped, and commit the records. |
| `release [--dry-run] [--no-pr]` | After a merge, from an up-to-date `main`: check, run `downloads`, publish tiles and downloads to the Blob store, and open a PR with the updated manifests. See [Releasing](#releasing). |
| `answers [--check\|--baseline]` | Which artifacts know the answers they were made from; record the rest. |
| `pull-drive` | The older way: the processed zips from the public Drive `processed/` folder, extracted into `data/`. |
| `estimate --year S` / `--all` | Estimate API calls, tokens and USD for the uncached pages (no API calls). It is an estimate: image tokens use OpenAI's patch formula, prompt text is a flat `config.EST_TEXT_TOKENS_PER_CALL` (~350) per call, and output is a flat `EST_OUT_TOKENS` per call. |
| `calibrate --year S --sheet ID` | Find the smallest label-reading scale that keeps 95% of full-resolution recall. |
| `districts --check [--against DIR...]` | The $0 accuracy check of the district reads: see [Checking the district reads](#checking-the-district-reads). |

`push` also exists: it bundles and uploads with rclone, if you have set rclone up.
It's optional; `bundle` plus a manual copy does the same job.

## Inputs

Everything a person decides is in git, under `inputs/`, so every checkout has it. `data/`
holds only what the pipeline can rebuild. Per series, `inputs/<series>/`:

- `reviews/<sheet>.json`: a reviewed fit, written by the editor. Commit it.
- `seeds/<sheet>.json`: a pinned rough fit, used instead of the automatic one; refine still
  runs from it. These are the sheets placed by matching another edition (`crossref`) or by
  hand-guided seeding; without the seed, a `--force` run would refit them from scratch. Delete
  a seed to let the pipeline place that sheet on its own again.
- `pages/<sheet>.json`: fields that override the machine `page.json`, e.g. `{"kind": "text"}`
  for a page the classifier took for a map.
- `overrides.csv`: zoning corrections (`blklot,block,code`); the research behind them is in
  `docs/research/zoning-overrides/`.

and `inputs/label_scale.json`, the calibrated label-reading scale per series, and
`inputs/parks.csv` (`name,blklot,since,source`): park lots, each `public` in every series whose
year is `since` (the year it became a park) or later, whatever its map zones it. Its lots come
from `sfzmaps parks`; a park without a documented year stays out. `inputs/park_maps.csv`
(`name,blklot,series`) is generated by `sfzmaps parks --maps` from the published maps: the first
map showing each park lot of `data/ref/` as public. That lot is `public` on every later map; with
a `since` too, from the earlier of the two. The shared step fails when the file no longer matches
the maps: run `sfzmaps parks --maps` and build again. Each series' `stats.json` counts the parks
in effect (`parks: {count, acres}`).

`inputs/sheet_neighbours.csv`: which sheets sit next to which (`series,sheet,side,neighbour,source,checked`)
for every series. Used by `sfzmaps.place.join` to build the neighbour graph for multi-sheet joining
and coupled crossing-TPS warping.

`inputs/districts.csv` (`district,west,south,east,north,covers`): named boxes in degrees used by
`sfzmaps place look --place` to label areas and select inspection boxes.

## Builds

`uv run sfzmaps build` rebuilds exactly what is stale, up to `-j` stages at once (default 4),
and records what it built. [DVC](https://dvc.org) keeps the record: `dvc.lock` (committed)
holds the content hash of every input and output of every stage, so a checkout can tell
whether its data matches its code and inputs (`uv run sfzmaps build --dry-run`, or
`uv tool run --from dvc==3.67.1 dvc status`).

- **Stages** (`sfzmaps build --list`): one per edition (`edition-1948`: run, paper,
  districts), one per 1980–2000 period (`period-1980-1990`: its zoning, height and
  special-use series, heights read before zoning), `today`, and `shared`, the merged
  archive the site reads. `pipeline/dvc.yaml` is generated from `sfzmaps.build`
  (`sfzmaps build --write-dvc-yaml`); a test keeps them equal.
- **The placement's stages.** Every series is placed by `sfzmaps.place.join` + coupled crossing-TPS warp
  (`sfzmaps place series <series>`, stage `warp-<series>`), into `data/warp/<series>/` and `data/stitch/<series>/`.
  Each sheet is warped at its own native scan resolution on CPU (no GPU and no cross-series resolution coupling).
  Before it: `frame` cuts every series' pages with the frame cutter's model (`sfzmaps frame --predict-only --series S ...`,
  into `data/frame/<series>/`). Each page's frame is the rectangle holding the most log odds of "inside the frame" in
  the network's output: every tilt on the network's own grid, then finer to page px, where the four sides and corners
  are refined with the learned frame-ink curve (`frame_ink`) blended with the network's patch probability so frame-border
  ink is cut while blank map paper stays kept. Duplicate scans (`inputs/<series>/duplicate_scans.csv`) are left out;
  `streets-<series>` reads each sheet with the street finder and finds its street crossings (`sfzmaps place streets
  <series>`, into `data/find/runs/all-pieces/sheets/<series>/` and `data/streets/<series>/`); `place-reference`
  builds `data/placeref/today.npz` from `data/ref/streets.parquet` (`sfzmaps place reference`). `frame` and `streets-*`
  take the GPU alone, and `warp-*` uses all CPU cores for parallel `gdalwarp`, so a build runs each of them with no
  other stage beside it. After `warp-<series>` (and `zonereader-publish*` for solved series), `publish-<series>`
  publishes the series' ink and paper tiles, manifest and review page from `data/warp/<series>/` (`sfzmaps tiles --year
  <series> --with-paper`, into `data/out/<series>/`; it never re-warps a sheet). Each edition or period stage keeps
  `data/work/<series>` (the old sheets that the district readers still read) and runs `sfzmaps run --no-publish` and
  `sfzmaps districts --no-review-page`. By hand, `sfzmaps run --year <series>` (without `--no-publish`) refuses any
  known series, naming its `publish-<series>` stage.
- **Recorded models.** `frame-model` (`data/frame/model/`, `data/frame/reducer.npz`) and `find-model`
  (`data/find/runs/all-pieces/model.pt`) are frozen: a build never refits them, it only reads them. To change one,
  refit it deliberately (`sfzmaps frame`, or `sfzmaps find train --run all-pieces`), then record it with `sfzmaps
  build --force frame-model find-model`, which only checks that the files are there. A page added anywhere, or new
  frame labels, make the model stale: `frame` then refuses, naming that refit. The frame model also holds the learned
  chances and corner-box bounds; a model without the current ones is stale, so `frame` refuses until `sfzmaps frame`
  refits them (the heads are kept when they are current).
- **Stale** means a stage's code (`src/sfzmaps`, except the editor), its inputs
  (`inputs/<series>`), the scans, the reference data or its own outputs changed. Inside a
  stage, the pipeline's own checks decide what is recomputed: sheets whose placement is
  current are skipped, and a layer is re-stitched and re-tiled only when its sheets, their
  warped rasters (by content), the stitch or tiling code, or the tiling settings changed (the
  fingerprint of each build is kept beside the layer as `<name>.inputs.json`). Districts work
  the same way: a series is read again only when its sheet files, its hand-made inputs, the
  parcels, the research table or the code the read runs changed (`districts_raw.parquet.inputs.json`),
  and republished only when its read, heights, overrides, rules or the joining code changed
  (`stats.json.inputs.json`); `districts --force` reads and publishes anyway. So most code
  changes rebuild in minutes. The dry run shows which stages would run.
- **Downstream only when it changed.** A stage that is not stale itself but comes after one that
  is waits for that one to run and be recorded, then is asked again (`dvc status STAGE`): when
  what its upstream stages wrote is unchanged where it reads, it doesn't run ("up to date after
  its upstreams"). Stale stages, and stages named with `--force`, always run.
- **Never spends money.** Stages run with `SFZMAPS_MAX_USD=0`: cached answers are free, and a
  read that would call the API fails the stage instead. Run that read yourself
  (`SFZMAPS_MAX_USD=5 uv run sfzmaps run --year S`, or `districts --series S`), then build again.
- **Fails loudly.** A stage fails when a command fails, when any of its sheets is in error
  (`score.json` reason `error: ...`, also on a retry), or when `paper` skips a series. A failed stage isn't recorded and the stages after it don't run.
- **Records what it was built from.** `build` refuses to start with uncommitted changes in
  `src/`, `inputs/`, `dvc.yaml` or the lock files, and stops recording if they change while it
  runs. One build at a time per data folder (`data/.build.lock`). Logs: `data/build-logs/`.
  Commit `dvc.lock` after a build.
- **Publishing checks it.** `site/scripts/publish-tiles.mjs` refuses to publish unless DVC says
  the data matches `dvc.lock`.
- `dvc repro` also works, one stage at a time.

DVC caches each recorded version in `.dvc/cache` as copy-on-write clones (`cache.type =
reflink,copy`), which cost no disk on APFS; never switch it to `hardlink` or `symlink`, because
the pipeline rewrites files in place. Stitch intermediates and the editor's caches are in
`.dvcignore`. To reclaim cache space, only ever run
`dvc gc --workspace --all-commits --all-branches`: a plain `dvc gc` deletes versions other
branches and worktrees still use.

**Worktrees.** In a new git worktree, run `pipeline/scripts/worktree-data.sh <main checkout>`.
It links `data/raw`, `data/ref` and `data/cache` to the main checkout and checks out `data/work`
and `data/out` exactly as that worktree's `dvc.lock` records them, from the shared cache. Never
link `work/` or `out/` between checkouts.

**Sharing** is [Shipping the cache](#shipping-the-cache): each commit's data and answers on the
Blob store.

## Shipping the cache (retired)

We no longer ship DVC build caches (`sfzmaps ship`) or gate PRs on `Cache shipped`: all active
placement, warp, zone-reader, and tiling stages run locally at `$0` via `uv run sfzmaps build`, and
only final site tiles and `/data` downloads are uploaded to Vercel Blob on release. Historical
paid vision-answer packs remain in `pipeline/cache-packs/` and can still be restored with
`uv run sfzmaps pull`.

## Releasing

`uv run sfzmaps release` does everything public after a merge, in order. It stops at the first
problem:

1. Checks: the tree is clean, `HEAD` is `origin/main` (after a fetch), and DVC data matches
   `dvc.lock`.
2. `sfzmaps downloads` (the GIS export).
3. `site/scripts/publish-tiles.mjs`, then `publish-downloads.mjs`, with the Blob token from
   `site/.env.local` or `SFZMAPS_ENV_FILE`, like `ship`.
4. If `site/lib/published.json` or `site/lib/downloads.json` changed: commit them on
   `release/<date>-<sha7>` (Pacific date), push, and open a PR (`gh`). Merging it deploys. With
   `--no-pr` it only commits. Nothing changed prints "nothing to release".

`--dry-run` runs the checks and export and passes `--dry-run` to both scripts; nothing is
uploaded, committed or pushed. The scripts stay runnable alone (see `site/README.md`). The
download page goes live on the first release that lists files.

## Toolchain

`pixi.toml` declares every system tool the pipeline runs, from conda-forge, and `pixi.lock`
pins each package's exact build and hash: GDAL 3.13.3 (`gdalwarp`, `gdal_translate`,
`gdaladdo`, `gdalbuildvrt`, `gdal_rasterize`, `gdalinfo`, `ogr2ogr`), poppler 26.10.0
(`pdftoppm`, `pdfinfo`), uv and git, plus Node 22 for the site. They install into `.pixi/`
inside the repository. Tile archives are written with the `pmtiles` Python library (in
`uv.lock`), so the separate pmtiles command-line tool isn't needed.

Every build stage depends on `pixi.toml` and `pixi.lock`, and `sfzmaps build` refuses to run
unless every tool comes from the pixi environment, so `dvc.lock` names the toolchain as well as
the code (`--system-tools` overrides it, loudly). Shortcuts from the repository root:
`pixi run build`, `pixi run doctor`, `pixi run doctor-renders`.

`sfzmaps doctor` lists each tool's version and where it comes from, and the GDAL and GEOS
versions the Python wheels bundle (rasterio, pyogrio, shapely; pinned by `uv.lock`, separately
from the GDAL tools). `--renders N` re-renders N PDF pages per series into a temporary folder
and compares them with the `page_sha256` their `page.json` recorded.

**Before changing any version in `pixi.toml`** (or running `pixi update`), run
`pixi run doctor-renders`. Page renders feed the vision-answer cache keys, so a poppler (or
font or image library) that renders different bytes makes labels and classification re-read,
and bill, every page that changed. With the current lock, 63 sampled pages (3 per series)
rendered byte for byte as the existing ones, which were made with Homebrew's poppler 26.10.0.

## Recreate without re-running

```sh
uv run sfzmaps fetch && uv run sfzmaps pull && uv run sfzmaps build
```

`fetch` mirrors the scans from Drive; `pull` brings this commit's processed data, reference data
and the answers it was made from ([Shipping the cache](#shipping-the-cache)); the hand-made
inputs are already in git. `build` then finds nothing to do. Re-reading costs **zero API spend
only if your renders are byte-identical** to the ones that filled the cache (the pixi toolchain
makes them so; `pixi run doctor-renders` checks). `page.png` is not shared; `run`
re-renders it from the raw scan, and the cache keys hash the image pixels.
`page.json` and `labels.json` store the `page_sha256` of the `page.png` they came
from. If your fresh render has the same hash, classification and labels count as
current and nothing is re-read. A different poppler (PDF render) or OpenCV version
can change the bytes. Then the labels are re-read and **billed**. Run
`uv run sfzmaps estimate --all` after `fetch` and `pull`, before `run`: it shows how
many calls would miss the cache. Either way, `run` re-warps and re-tiles locally
where outputs are missing.

Hand-made inputs (reviews, seeds, page corrections, zoning overrides, the label scale) are in
git under `inputs/` (see [Inputs](#inputs)), so `pull` never touches them; it skips any an older
bundle still carries.

## The pass rule

A sheet **passes** when, measured on **held-out blocks** (blocks left out of the
warp fit, 5 folds):

- median corner error ≤ `PASS_MEDIAN_FT × k` (7 ft × k), and
- 95th-percentile corner error ≤ `PASS_P95_FT × k` (15 ft × k), and
- the sheet is not misplaced, the fit converged, placement was unambiguous, at
  least 40 corners were scored, and real change is at most 15% of matches.

**Scale factor (owner's decision).** Corner error is roughly constant in scan
pixels, and the 1980+ PDFs are coarse office-copier scans (~4 ft/px against
~2.7 ft/px for 1929–75). So `k = max(1, ft_per_px / 2.7)`
(`config.PASS_REF_FT_PER_PX`), where `ft_per_px` is the sheet's final transform
scale (the median local scale over the page). A 4 ft/px sheet passes at median
≤ 10.4 ft and p95 ≤ 22.2 ft.

**Bar history (owner's decisions).** 5 ft / 12 ft on 2026-10-29; relaxed to
7 ft / 15 ft on 2026-10-30, once the zoning colors followed today's lot lines,
because the sheets between 5 and 7 ft (at most 4 screen pixels at z18) didn't
look misaligned. Each `score.json` records `ft_per_px`, `pass_scale_k`,
`pass_median_limit_ft` and `pass_p95_limit_ft`. The review page and the editor
show the limit that was actually applied.

Every other map sheet is `needs_review`, with the first failing reason
(`misplaced`, `not_converged`, `ambiguous_placement`, `too_few_matches`,
`excess_real_change`, `holdout_median`, `holdout_p95`, `insufficient_anchors`, or
`error: ...`). `sfzmaps crossref` retries flagged sheets by matching them to the
same sheet in another edition that passed; see the commands table. Non-map pages (covers, text, indexes, legends) are skipped and keep
their kind in `page.json`.

## Coupled sheet placement and warp (`sfzmaps place series`)

Every series is placed and warped as a coupled multi-sheet citywide fit on CPU (`sfzmaps place series <series>`,
stage `warp-<series>`). See [src/sfzmaps/place/README.md](src/sfzmaps/place/README.md) for the full
walkthrough of the 7-step street-prior join and coupled crossing-TPS warp.

Each finished sheet under `pipeline/data/warp/<series>/<sheet>/` holds:

| File | What |
|---|---|
| `transform.json` | exact per-sheet affine base plus `"correction": {"file": "correction.npz"}`; load with `SheetTransform.from_json(d, folder=...)` |
| `correction.npz` | smooth 50 px displacement residual grid (`Correction`) |
| `scores.json` | coupled world/seam residuals, pad/edge shifts, and series summary |
| `warped.tif`, `warped_paper.tif` | the warped ink and opaque-paper GeoTIFFs, each with its `.footprint.geojson` |

## The zone reader (`sfzmaps zonereader`)

The zone reader reads San Francisco's historic zoning and height maps locally on CPU/MPS without LLM API calls.
Per-series outputs (`sfzmaps zonereader --series S <command>`) write uniformly under `data/zonereader/<series>/`,
and shared learned models (`inknet/`, `boundary/`, `codenet/`, `pattern/`) live under `data/zonereader/`.

### Modules (`src/sfzmaps/zonereader/`)

- `paths`, `runs`: per-series and shared paths (`sfzmaps.threads` pins BLAS/OpenMP to one thread for reproducible wall
  and assembly runs).
- `grid`, `codes`: the 4 ft/px city raster shared by the page, lots, and walls; four geographic quarters (`quarter_of`:
  `nw`, `ne`, `sw`, `se`) and 4-fold spatial K-D tree OCR folds (`ocr_fold_of`); era-aware canonical zoning and height
  codes (`canon_for_series`, `NAMED_NCDS`).
- `page`: merges warped sheets onto the city grid cropped uniformly from `data/frame/<series>/<sheet>/outside.png`
  (`sfzmaps zonereader page`).
- `table`, `lots`: loads the April 2000 parcel table and rasterizes lots and neighbour pairs onto the grid
  (`sfzmaps zonereader lots`).
- `codenet/`:
  - `inknet`: synthetic-trained 6-channel dilated-ASPP U-Net (`code_text`, `other_text`, `zoning_border`, `block_line`,
    `arrow_shaft`, `arrow_tip`) at 3.0 ft/px (`sfzmaps zonereader inknet-train`).
  - `model`, `spotter_model`, `spotter_train`, `spotter`, `synth`, `glyphbank`, `calibration`, `infer`, `data`:
    shared Seq2Seq/geometry primitives (`model`) and 4-fold spatial K-D tree held-out `ZoneSpotter` (single-scale
    3.0 ft/px oriented box detector + learned continuous 360° RoI orientation head + 2D-attention Seq2Seq recognizer
    with era-constrained Trie beam search + nested out-of-fold calibration).
  - `arrow`, `arrow_benchmark`: 4-fold held-out sheet-wide 7-channel `ArrowNet` detecting leader arrows and assigning
    each arrow tip to the kept `ZoneSpotter` code box where its shaft terminates (`sfzmaps zonereader codenet-train`,
    `codenet-score`, `prints`, `benchmark-arrows`).
- `boundary/`, `walls`: 4-fold quarter-held-out `WallMapNet` U-Net over `InkNet` channels predicting dense district
  boundary maps (`sfzmaps zonereader boundary`) and calibrated parcel-pair wall log-odds (`sfzmaps zonereader walls`).
- `pattern/`: 4-fold quarter-held-out 6-class `PatternNet` U-Net (`1R`, `2R`, `C`, `LI`, `HI`, `U`) for the 1921–1948
  fill-pattern maps, boundary-aware MRF smoothing, and multi-zone large-parcel splitting (`sfzmaps zonereader
  pattern-train`, `pattern-infer`).
- `assemble`, `city`, `labels`, `temporal`, `reviews`: wall-bounded average-linkage region assembly for line maps
  (1960–2000), uncertainty-gated temporal blending across adjacent eras, optional human review overrides
  (`inputs/zonereader-reviews/<series>.csv`), and ranked review queues (`review_queue.{json,html}`). Unmapped parcels
  (e.g. missing sheets) are isolated as `UNKNOWN` rather than flooded across gaps.
- `energy`, `search`, `mincut`, `qpbo`: MRF energy and max-flow/QPBO inference used by pattern-map smoothing.
- `borders`, `measures`, `holes`, `published`, `report`, `benchmark`, `differences`: April 2000 table evaluation
  (`score`, `holes`, `published`), held-out owner ground-truth benchmarks (`benchmark`), and visual diff pages
  (`differences`).

### Inputs and grid

Hand-made and downloaded inputs live in git under `inputs/`:

- `inputs/zoning-2000/`: the April 2000 zoning table (`april2000.geojson.gz`, downloaded via
  `sfzmaps zonereader fetch-table`, with `PROVENANCE.md`) and `table-corrections.csv` (used only in scoring).
- `inputs/hand-labels-training/`: human-verified training annotations for `ZoneSpotter` (`ocr_training_boxes.csv`,
  `code_crops.csv`), `ArrowNet` (`arrow_crops.csv`, `leader_arrows.csv`), the frozen real-map arrow benchmark
  (`arrow_benchmark.csv`), and `PatternNet` (`pattern_areas/`, `pattern_blocks.csv`). Created/audited with
  `scripts/label_server.py`.
- `inputs/hand-labels-2000/label_fixes.csv`: audited 2000 leader arrows and code fixes used in `zonereader-codenet`
  training.
- `inputs/code-check-1921*`, `inputs/code-check-1960-lots`, `inputs/code-check-2000`: owner ground-truth checks.

The city grid (`sfzmaps.zonereader.grid`) is one north-up raster in EPSG:2227 feet at 4 ft/px, 11,900 × 9,825 px,
top-left corner `(5979300, 2124100)`: `col = (x − 5979300) / 4`, `row = (2124100 − y) / 4`.

### Commands

All commands run from `pipeline/` as `uv run sfzmaps zonereader [--series S] <command>`:

- `page` (stage `zonereader-page-<S>`): merges warped sheets cropped by `outside.png` into
  `data/zonereader/<S>/page/{ink.png, sheets.png, frames.json}`.
- `lots` (stage `zonereader-lots-<S>`): paints parcel polygons and neighbour pairs into
  `data/zonereader/<S>/lots/{lots.npz, table.parquet}`.
- `inknet-train` (stage `zonereader-inknet`): trains the synthetic 6-channel `InkNet` separator into
  `data/zonereader/inknet/`.
- `boundary` (stage `zonereader-boundary`): trains the 4 quarter-held-out `WallMapNet` models on `2000-digital-zoning`
  into `data/zonereader/boundary/`.
- `codenet-train` (stage `zonereader-codenet`): trains the 4 K-D tree held-out `ZoneSpotter` + `ArrowNet` models with
  nested out-of-fold calibration into `data/zonereader/codenet/`.
- `codenet-score` / `prints` (stage `zonereader-codenet-score-<S>`): runs held-out `ZoneSpotter` + `ArrowNet` over
  every warped sheet of series `S`, writing `prints/prints.parquet` and `codenet/scores.npz`.
- `walls` (stage `zonereader-walls-<S>`): predicts held-out `WallMapNet` boundary log-odds for every parcel pair into
  `data/zonereader/<S>/walls/walls_{nw,ne,sw,se}.npz`.
- `pattern-train` (stage `zonereader-pattern`) / `pattern-infer`: trains the 4 quarter-held-out `PatternNet` models
  on 1921–1948 dense area masks and infers parcel posteriors + 8 ft/px split grids into
  `data/zonereader/<S>/pattern/`.
- `assemble RUN [--walls DIR] [--true-borders]` (stage `zonereader-assemble-<S>`, runs `assemble final`; spawns
  `assemble-quarter` per held-out quarter): assembles per-lot zoning/height assignments into `runs/final.npz`, writes
  `review_queue.{json,html}`, and on `2000-digital-zoning` writes `report.{json,md}` and `data_errors.npz`.
- `benchmark`, `benchmark-arrows`, `score`, `holes`, `published`: evaluation against April 2000 ground truth, owner
  spot-checks, and the frozen human arrow benchmark.
- `publish [--series S] [--root DIR] [--page DIR] [--published ...] [--force]` (stage `zonereader-publish-<S>`):
  publishes `out/<S>/districts/` from `assemble/runs/final.npz` via `districts/solved.py`, applying unzoned blocks,
  overrides, heights, and parks; with `--page`, writes a visual diff report (`zonereader/differences.py`).

### Concurrency, determinism, and fresh-clone check

- **Single-threaded BLAS (`sfzmaps.threads`)**: `walls` and `assemble` pin BLAS/OpenMP to 1 thread so outputs do not
  vary by core count.
- **GPU serialization (`sfzmaps.gpu`)**: Apple Silicon MPS training and inference take an exclusive lock on
  `/tmp/sfzmaps-mps.lock` so concurrent processes do not contend on Metal kernels.
- **Max-flow dependency**: `zonereader/mincut.py` uses OR-Tools' `SimpleMaxFlow` (Apache-2.0).
- **Fresh-clone check** (`scripts/fresh_clone_check.sh [--clone DIR] [--ref DIR] [--dry-run] [STAGE...]`): clones
  `origin`'s branch into `data/fresh-clone/`, runs each stage (`zonereader-page-2000-digital-zoning`,
  `zonereader-lots-2000-digital-zoning`, `zonereader-boundary`, `zonereader-inknet`, `zonereader-codenet`,
  `zonereader-codenet-score-2000-digital-zoning`, `zonereader-walls-2000-digital-zoning`,
  `zonereader-assemble-2000-digital-zoning`), and compares outputs with `scripts/compare_outputs.py` (exact for
  data/assembly stages, ignoring wall-clock `seconds` in `summary.json`; non-empty checkpoint and `training.json`
  verification for `.pt` model stages).


## The street-and-block finder (`sfzmaps find`)

One network reads a scanned historic zoning map and gives, at every pixel, the chance of two things: street and block
edge. It doesn't look for zoning borders. It is shown only the scan and the frame cut. Its labels come from what
matches the print: modern lots for the series marked `lots` (the April 2000 table's lots for the three `2000-digital`
series, each other series' own year's lots), and hand-marked crops for the rest. It's research: nothing published
reads it yet, and `sfzmaps build` doesn't run it. Everything is $0 (no API calls).

| Command | What it does |
|---|---|
| `sfzmaps find sheets [--series S]` | lists the map pages the finder reads (duplicate scans left out) |
| `sfzmaps find labels --series S [--sheet H ...] [--placement warp\|work] [--look]` | makes a series' labels from its lots, and each sheet's street labels and block-edge cut statements through its placement; reports the street labels by px and by the sum of their weights |
| `sfzmaps find crops [--set train\|choose\|test] [--look]` | labels every hand crop and prints its areas and warnings, then any choosing crop lying on a test crop's ground; exits 1 on a bad crop or an overlap |
| `sfzmaps find ruled --sheet S/H --box x0,y0,w,h [--zoom Z] [--tiles N]` | draws close-ups with page-pixel rulers, to mark a crop from (`--zoom`: the tiles' enlargement, 4 by default; `--tiles`: cut the box into N x N tiles, 2 by default) |
| `sfzmaps find train --run R --sheet S/H ... [--no-noise] [--unbroken] [--no-resize] [--seed N] [--no-trace] [--steps N] [--every N] [--device cpu\|mps] [--look]` | trains on the named lot-labelled sheets and every `train` crop, each tile shown at a print size measured from the sheets the finder is used on; keeps the last step (the `choose` crops' score at each checkpoint is logged as a held-out trace and chooses nothing); `--steps` and `--every` are engineering settings (train N steps, or checkpoint every N, instead of the recipe's); `--device` is cpu or mps (mps where there is one); `--look` also draws training tiles without and with noise |
| `sfzmaps find count --run R [--device cpu\|mps]` | reads every `choose` and every `test` crop with the run's kept model and measures each set alike and on its own: the found areas are the connected pieces of ground the model calls not street; it counts their panoptic quality (how well they match the answer key's areas, counting stray areas and missed ones), blocks found, held whole, joined, cut up or lost, street and block ground, and block-boundary distances in feet both ways (answer key to model edge, model edge to answer key), per crop, per era and pooled; `--device` is cpu or mps (mps where there is one) |
| `sfzmaps find read --run R --sheet S/H ... \| --series S [--device cpu\|mps]` | reads whole sheets with the run's kept model at the page's own size and writes, per sheet, the read (the chance of street and of a block edge at every pixel, `runs/<run>/sheets/<series>/<sheet>.npz`) and a RESULT picture beside it (the scan with the ground the model calls street tinted and its block edges drawn); duplicate scans are never read |

Inputs, in git: `inputs/find/label_sources.csv` (each series' era and the lots that label it),
`inputs/find/unlabelled_lots.csv` (lots that carry no lot label: the two parks held as one lot; see
`inputs/find/README.md`) and the hand crops,
`inputs/find-labels/<set>/<series>/<sheet>__<x0>_<y0>_<w>_<h>.json` (how to draw them: `inputs/find-labels/README.md`).
It also reads the scans, the frame cuts and the warp's placements under `data/`. Outputs, under `data/find/`:
`labels/<series>/` (the label files), `look/` (pictures), and `runs/<run>/` (`model.pt`, `log.json`, `counts.json`,
and each choosing and test crop's read and picture as `reads/<set>/<series>__<crop>.npz` and
`look/<set>/<series>__<crop>.png`; each whole sheet read by `find read` as `sheets/<series>/<sheet>.npz` and `.png`).

The hand crops are training and scoring images, never results: nothing reads them as the map's answer. The ground
under the `choose` and `test` crops is left out of all training, on every year's scan, and a choosing crop may not
lie on a test crop's ground. The design is `docs/superpowers/specs/2026-11-23-street-and-block-finder-design.md`;
the first runs are written up in `docs/research/street-and-block-finder-first-chain-2026-11-23.md`.

## Where outputs land

Everything is under `pipeline/data/` (git-ignored; set `SFZMAPS_DATA_DIR` to move it):

- `raw/`: the Drive mirror.
- `ref/`: the reference data, the `refdata` stage's output (DVC-tracked and shipped like any
  output): DataSF parcels, streets, today's zoning, Rec and Park properties
  (`rec_park_properties.parquet`), and NPS land tracts (`nps_tracts.parquet`).
- `cache/llm/`: cached API answers.
- `work/<series>/<sheet>/`: per-sheet rendered pages (`page.png`, `page.json`) and
  historical work outputs. Machine output only: everything a person decides is in `inputs/`.
- `warp/<series>/<sheet>/`: coupled crossing-TPS placements and warped GeoTIFFs (see
  [Coupled sheet placement and warp](#coupled-sheet-placement-and-warp-sfzmaps-place-series)).
- `out/<series>/`: `<series>.pmtiles`, `<series>-paper.pmtiles`, `manifest.json` (per-sheet status,
  `needs_review` reasons, scores, limits, bounds), `review.html`.
- `out/ref/blocks.pmtiles`: today's blocks for the review pages.
- `out/run-<timestamp>.log`: tracebacks for any sheet that errored.
- `tmp/`: scratch while tiling (outside `out/`, which DVC versions); safe to delete when no
  build is running.
- `share/`: the `bundle` output.

## Checking the district reads

Measure every change to the district readers before shipping it. Nothing here calls the API.

1. Before the change: `uv run sfzmaps districts --snapshot data/check/before`.
2. Make the change and rebuild.
3. Compare: `uv run sfzmaps districts --check --against data/check/before`. It prints one column
   per source:
   - **Review cases** (`inputs/district_cases.csv`): known artifacts, each a bbox with the code
     wrongly read there and the right ones. The counts are wrong / right lots in the box. `seam`
     and `other` cases should go down. `harm` cases mark areas that an earlier change broke, and
     they must stay right.
   - **Answer keys** (`tests/fixtures/district_keys/`).
   - **Same base drawing**. 1960 and 1964 share their drawings, and 1996-2000 p25-p36 and
     2000-digital p01-p12 are two scans of the same twelve drawings. Agreement between them needs
     no key, so it is the best single measure of how repeatable the reader is.
   - **Adjacent eras**. Real rezonings lower these too, so look for drops rather than maximising them.
   - **The largest clusters where the same-base maps disagree**: where to look for new cases. Check
     one against the scans, then add it to `inputs/district_cases.csv` (commit it).
4. Look at the whole city: `uv run sfzmaps districts --map S --against data/check/before` writes
   `data/check/S.png`. It shows before | now, with lots coloured by zoning class and sheet
   footprints outlined. Regressions no case covers show up here.

An experiment can write `<series>_raw.parquet` files (columns `blklot`, `code`, `source_sheet`)
into a directory and pass it to `--against`, with no rebuild.

## Credit: 1948

The 1948 atlas photographs come from the **David Rumsey Map Collection**, not the
owner's scans. Anything published from the 1948 series must carry the credit
"David Rumsey Map Collection, David Rumsey Map Center, Stanford Libraries" (`config.RUMSEY_CREDIT`;
likely CC BY-NC-SA). The pipeline writes it into the 1948 PMTiles attribution,
manifest and review page. Keep it wherever the overlay is shown.
