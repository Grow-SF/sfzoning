# Notes for AI coding agents

Read `CONTRIBUTING.md` first; it covers setup, tests and the pull request
flow. `pipeline/README.md` and `site/README.md` cover each part in depth. This
file lists what an agent is most likely to get wrong here.

## Running things

Whenever work could run in parallel, run it in parallel by default: for example
one `sfzmaps districts --series S --republish` per series, and separate test
suites side by side. Keep steps that depend on each other in order (`--shared`
needs every series first).

## Secrets

Never print, log, cache, copy or commit `site/.env.local` or any Vercel/Blob token.
The pipeline itself requires zero API keys or secrets and runs 100% locally.

## Data and tiles

- Hand-made inputs (reviews, seeds, page corrections, zoning overrides, training labels) live
  in git under `pipeline/inputs/`; commit them. Don't put anything a person decided into
  `pipeline/data/`.
- Rebuild with `uv run sfzmaps build` (parallel, local, $0, recorded in `pipeline/dvc.lock`),
  not by running commands by hand, and commit `dvc.lock` afterwards. A fresh clone with zero
  local data or secrets can run `sfzmaps build` directly to fetch raw scans, train every model,
  warp every series, run the zone reader across all 18 series, and publish every tile & district
  archive. In a worktree, set up data with `pipeline/scripts/worktree-data.sh`; never link
  another checkout's `data/work` or `data/out`.
- Run the pipeline with the tools pinned in `pixi.toml` (`pixi shell`, or `pixi run ...`);
  `sfzmaps build` refuses tools from elsewhere. Before changing a version there or running
  `pixi update`, check renders with `pixi run doctor-renders`.
- Keep DVC's cache type `reflink,copy`; `hardlink`/`symlink` corrupt the cache because the
  pipeline rewrites files in place. Never run a bare `dvc gc`.
- The warp's corrected sheets live in `pipeline/data/warp/`, made by `uv run sfzmaps place series <series>` (the `warp-<series>`
  build stages); see "Coupled sheet placement and warp" in `pipeline/README.md`.
- Never commit `pipeline/data/`. It's gigabytes and fully reproducible from `sfzmaps build`.
- Published tiles are served from Vercel Blob. Don't overwrite a published
  `.pmtiles` in place: readers with the page open break mid-session. Upload
  a changed archive under a new path, or accept that open tabs need a reload.
- A production build of the site must never point at local tiles
  (`scripts/check-tiles-env.mjs` enforces this; don't bypass it).

## Readers' corrections

Issues labelled `correction` come from the site's corrections tray. Process them with the
`processing-map-corrections` skill (`.claude/skills/processing-map-corrections/SKILL.md`):
check every scan crop before applying anything.

## Faithfulness to the historic maps

- The paper layer shows the scans as scanned. Don't upscale them, vectorize
  them, or draw anything that isn't in the scan. The only edits are the cream
  tint on the 1-bit scans, erasing printed border rules and binding shadows,
  and plain paper filling gaps between sheets.
- Zoning boundaries come from modern lot lines (DataSF parcels), never from
  tracing the scan.
- Where a street really moved, keep the historic position; don't warp the
  scan to fit today's streets.

## Credits and licenses

Keep the attribution "Based on sfzoning.com by Steven Bacio for GrowSF
(https://growsf.org)", the David Rumsey credit wherever 1948 imagery shows,
and the license notices. See `NOTICE` and `LICENSING.md`. Shipped code
(`pipeline/`, `site/`) must not combine GPL-family (copyleft) dependencies that
would put the code under their terms; MIT, BSD, ISC and Apache-2.0 are fine,
and LGPL only as a separate library.

## Modeling and inference

- **No hard cliffs — use probabilities, priors, and posteriors**: Never discard
  strong evidence or switch branches via arbitrary binary cutoffs (e.g., hard
  residual thresholds or all-or-nothing gates). Score competing hypotheses with
  continuous log-likelihoods / posteriors and combine multiple noisy estimates
  (such as pairwise geometry and reference-map fits) via precision-weighted
  Bayesian updates rather than `if/else` cliffs.
- **Unified, learned behavior across eras**: Run the same pipeline across all
  series without year-specific hacks or hardcoded angle/heuristic rules; when
  a heuristic fails, fix the probabilistic model or train a calibrated model.

## Replacing old code

When a new subsystem replaces an older one (frame cutter, placement, warper,
stitcher, reader), be relentless about deleting the old code in the same PR:

- Trace **every** caller across the codebase, migrate all of them onto the new
  replacement, and delete the old heuristic, fallback, helper, and tests
  immediately.
- Do not retain obsolete code "for historical reasons", backwards compatibility,
  or because an older build stage is `frozen=True`.

## Checking your work

- Tests: `cd pipeline && uv run pytest`; in `site/`, `npm run lint`,
  `npx tsc --noEmit` and `npm test`. GitHub runs these on every pull request.
- There are no browser tests. If you changed the site, say what you changed
  and the owner checks it by eye on the running site.
- Passing tests aren't enough for map rendering. Seams, stray lines and
  missing ink have all slipped past the tests here. After changing warping,
  stitching or tiling, render the affected area and look at it; check the
  sheet seams and the solid-black districts.
- Don't trust summary medians or zoomed-out thumbnails alone on periodic street
  grids (like Chinatown or the Mission): a 1–4 block grid-aliased shift can
  still report low residual and high tie counts. Inspect high-resolution zoomed
  street overlays and color-coded seam crops on tricky sheets.
- Story text describes what's on screen. If you change a step's view or
  colors, check the text still matches.
