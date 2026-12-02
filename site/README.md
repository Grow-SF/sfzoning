# sfzoning.com: the scrollytelling site

A Next.js (App Router) site that tells the story of San Francisco's zoning on the city's own
historic zoning maps, then lets readers explore every map. The story copy is a **draft**
(`content/story.ts`); a dev-only banner says so.

Maps are MapLibre GL with [PMTiles](https://github.com/protomaps/PMTiles) archives produced by
the pipeline (`../pipeline/data/out`). There is no third-party basemap, font CDN or tracking:
the basemap is our own `ref/blocks.pmtiles` and fonts are self-hosted by `next/font`.

## Development

Node 22 comes pinned with the repository's other tools: `brew install pixi` once, then
`pixi shell` from the repository root (see `pipeline/README.md`, Setup). Your own Node 22+
works too.

```sh
cd site
npm install            # also copies the MapLibre worker into public/maplibre/
npm run tiles          # tile server on http://127.0.0.1:8787 (serves ../pipeline/data/out)
npm run dev            # http://localhost:3000 (builds public/data/rules.json first)
```

- `scripts/serve-tiles.mjs` is a static server with HTTP Range and CORS, the two things
  PMTiles needs. `TILES_DIR` and `PORT` override its directory and port.
- `NEXT_PUBLIC_TILES_BASE_URL` points the site at the tiles (default `http://127.0.0.1:8787`).
  It is inlined at build time, so set it before `next build`. A production build
  (`VERCEL` set or `NODE_ENV=production`) stops in `prebuild` if it is unset or not https;
  `ALLOW_LOCAL_TILES=1` lets a local production build use the local tile server.
- The site picks up whatever the pipeline has published. The shared districts name the eras
  they cover (`lib/districts.ts`); an era they don't cover shows its scan with a "district
  colours are coming" note instead of failing.

### Loading the story ahead

Everything read from an archive goes through one 32 MB in-memory byte cache (`lib/archiveCache.ts`),
shared by both maps, because the browser's HTTP cache isn't reliable for range reads. When the story
map goes idle at a step, it preloads the tiles for both neighbouring steps' cameras (`lib/preload.ts`):
the scans on screen, the neighbour's scans and the shared districts. A step whose scans finished
preloading cross-fades during its pan; otherwise the old scan is held until the new one has loaded and
the camera has stopped, or for at most 8s (`lib/scanHold.ts`). Only the last 6 destinations count as
preloaded, so an entry doesn't outlive its bytes in the cache. A failed preload is silent: it counts as
not preloaded, and replaces the archive so its failed read can't reach the map.

### Tests

```sh
npm test               # vitest: content, palette colour-blind checks, lib helpers
```

There are no browser tests; the owner checks the site by eye.

## Production build

```sh
NEXT_PUBLIC_TILES_BASE_URL=https://tiles.example.org npm run build
npm start
# or, against the local tile server:
ALLOW_LOCAL_TILES=1 npm run build
```

Optional: `NEXT_PUBLIC_SITE_URL` (default `https://sfzoning.com`) makes Open Graph URLs absolute.
The share image is `app/opengraph-image.jpg` (today's zoning, screenshotted from the site).

## Deploying

Live at https://www.sfzoning.com (Vercel project `growsf/sfzoning`, root directory
`site`; `sfzoning.com` redirects to `www`). Tiles are in the Vercel Blob store
`sfzoning-tiles` (public, sfo1); `NEXT_PUBLIC_TILES_BASE_URL` is set to its URL in every
environment. To deploy from a checkout: `vercel deploy --prod` from the repository root
(`.vercelignore` keeps `pipeline/` data out of the upload).

The usual way is `uv run sfzmaps release` in `pipeline/` (checks, then both publish scripts, then a
PR with the updated manifests; see the pipeline README, "Releasing"). The scripts stay runnable
alone (`scripts/publish-tiles.mjs`, `scripts/publish-downloads.mjs`, each with `--dry-run`).

`publish-downloads.mjs` writes `lib/downloads.json`, `lib/download-versions.json`,
`lib/download-releases.json` and `lib/sheet-numbers.json`; commit all four. When the set of
current files changed, it also makes a release: four stored zips (the whole release, and GeoJSON,
GeoPackage and Shapefile) uploaded to `downloads/releases/<id>/` on the store. They are built
first under `pipeline/data/downloads/releases/`, which needs about 8 GB of free disk today. Each
member is read from its local file when there is one, else streamed from its published copy on
the store, and checked against its recorded sha256 either way.

`--release-only` makes a release of what is already published, from the committed
`lib/downloads.json` alone: no `index.json`, no data uploads. Sheets are read from
`pipeline/data/work/` (DVC) when present, or `pipeline/data/warp/` for a series whose sheets say
`"root": "warp"` (placed by the stitch), everything else from the store. It writes only
`lib/download-releases.json`. Try it with `--dry-run` first: that prints the release and its zips
and uploads nothing.

To publish changed tiles, with `BLOB_READ_WRITE_TOKEN` from `vercel env pull`:

```sh
NEXT_PUBLIC_TILES_BASE_URL=<store url> node --env-file=.env.local scripts/publish-tiles.mjs --dry-run
NEXT_PUBLIC_TILES_BASE_URL=<store url> node --env-file=.env.local scripts/publish-tiles.mjs
```

It never overwrites a file. A changed file goes up as `<name>-<hash of its bytes>.<ext>`, and
`lib/published.json` maps its usual path to that name. Commit that file and deploy: the site reads
only the names it shipped with, so pages already open keep working, and rolling back a deployment
rolls back its data too. Keep old files until open tabs have had time to reload.

The general recipe, for other hosts:

The site deploys to Vercel as a normal Next.js app. The tiles do **not** go in git or in the
Vercel build (about 1.2 GB); they go to object storage that supports HTTP Range requests, and
the site reads them from there.

### 1. Upload the tiles

Upload, preserving paths relative to `pipeline/data/out/`:

- `**/*.pmtiles` (scans, `shared/districts-*.pmtiles`, `ref/blocks.pmtiles`)
- `**/manifest.json`
- `**/stats.json` (the explorer's chart reads `<series>/districts/stats.json`)

Skip the pipeline's scratch directories (`tuning/`, `par/`, `final/`) and everything else
(`*.fgb`, `*.vrt`, `cut/`, `review.html`, logs). For example, with Cloudflare R2 or S3 via
`rclone` (a remote named `tiles` already configured):

```sh
cd pipeline/data/out
rclone copy . tiles:sfzoning-tiles \
  --include "*.pmtiles" --include "manifest.json" --include "stats.json" \
  --exclude "tuning/**" --exclude "par/**" --exclude "final/**" \
  --header-upload "Cache-Control: public, max-age=86400" --progress
```

or with the AWS CLI:

```sh
aws s3 sync pipeline/data/out s3://sfzoning-tiles \
  --exclude "*" --include "*.pmtiles" --include "*manifest.json" --include "*stats.json" \
  --exclude "tuning/*" --exclude "par/*" --exclude "final/*" \
  --cache-control "public, max-age=86400"
```

Treat uploaded archives as immutable: a `.pmtiles` file overwritten while a reader has the
page open breaks that reader's Range reads (locally, district colours vanished for a session
while the pipeline rewrote them). Upload a changed archive under a new path, or accept
that open tabs need a reload.

### The shared districts

The story and the explorer both store each lot and district line once, with a number, and look up
what that number looks like in each year (`lib/lookupLayer.ts`). Switching years changes one value
and loads nothing. Without these files the map shows only the scans, with a note. The stats chart
reads each series' `stats.json`.

The layer draws MapLibre's own tile buffers, which MapLibre doesn't publish as an API, so
`maplibre-gl`'s version is pinned exactly. After upgrading it, check the explorer by eye in all
three views.

After publishing or republishing any series:

```sh
cd pipeline && uv run sfzmaps build   # no API calls; rebuilds what is stale, shared districts included
```

Then publish and deploy as described under [Deploying](#deploying). A new era's data appears on
the site with that deploy.

Serve `.pmtiles` as `application/octet-stream` (or `application/vnd.pmtiles`) **without**
`Content-Encoding: gzip`: a CDN that compresses the archive breaks Range reads.

### 2. CORS on the bucket

The browser fetches tiles cross-origin with a `Range` header, so the bucket needs:

```json
[
  {
    "AllowedOrigins": ["https://sfzoning.com", "https://*.vercel.app"],
    "AllowedMethods": ["GET", "HEAD"],
    "AllowedHeaders": ["Range", "If-Match", "If-None-Match"],
    "ExposeHeaders": ["Content-Range", "Content-Length", "ETag", "Accept-Ranges"],
    "MaxAgeSeconds": 86400
  }
]
```

Check it from a shell:

```sh
curl -sI -H "Origin: https://sfzoning.com" -H "Range: bytes=0-16383" \
  https://tiles.example.org/ref/blocks.pmtiles   # expect 206 and Access-Control-Allow-Origin
```

### 3. Point the site at it

In the Vercel project settings set `NEXT_PUBLIC_TILES_BASE_URL` to the bucket's public URL
(a custom domain such as `https://tiles.sfzoning.com`, no trailing slash needed) for
Production and Preview, then redeploy (the variable is inlined at build time). Before
publishing, remove the draft status: the story copy needs the owner's review.

## Lighthouse (mobile)

Lighthouse 12.8.2, mobile emulation (Moto G Power, slow 4G, 4× CPU throttle), headless
Chrome, against `next build && next start` with tiles from the local tile server, 2026-10-30:

| Page     | Performance | Accessibility | Best practices | SEO | FCP   | LCP   | TBT    | CLS |
| -------- | ----------- | ------------- | -------------- | --- | ----- | ----- | ------ | --- |
| `/`      | 88 (87–88)  | 100           | 96             | 100 | 1.2 s | 3.5 s | 190 ms | 0   |
| `/about` | 91          | 100           | 100            | 100 | 0.9 s | 3.5 s | 30 ms  | 0   |

```sh
npx lighthouse@12.8.2 http://127.0.0.1:3000/ --form-factor=mobile --chrome-flags="--headless=new"
```

Notes:

- Before the map was deferred, `/` scored 44 for performance (LCP 7.7 s, TBT 2.7 s): MapLibre
  started during hydration and its WebGL work held the headline's paint. It now loads after
  the page's `load` event and an idle callback (`components/StoryMap.tsx`).
- The remaining LCP is the headline waiting on its web font (Newsreader, self-hosted).
- Best practices is 96 on `/` only because the browser logs 404s for the district tiles of
  eras the pipeline hasn't published yet (1921, 1929 and 1935 at the time of the run). They
  go away as those eras are published.
- Headless Chrome renders WebGL in software, so the map costs more here than on a phone's GPU.
