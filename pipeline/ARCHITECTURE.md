# `sfzmaps` Pipeline Architecture, Models, Math, and Assumptions

This document describes the complete, self-contained execution graph of `uv run sfzmaps build` from a fresh git clone: every stage, every learned model, how each model is trained and calibrated, the mathematical formulations behind placement, warping, zone reading, and assembly, and the explicit modeling assumptions and known limitations.

A fresh clone requires **zero local caches, zero pre-trained weights, and zero API keys or secrets**. Running `uv run sfzmaps build` executes all **208 DVC-tracked stages** across **22 map series** (`339` warped map sheets drawn from `428` raw archive pages) to produce every georeferenced raster tile archive (`.pmtiles`) and the unified historical zoning dataset (`1921` through `today`).

---

## 1. End-to-End Stage DAG (`sfzmaps build`)

`sfzmaps build` (`src/sfzmaps/build.py`, materialized into `pipeline/dvc.yaml` and hash-locked in `pipeline/dvc.lock`) runs stale stages in topological order up to `--jobs N` concurrently, with two exclusive resource locks so GPU stages overlap cleanly with CPU work:

- **GPU lock (`gpu=True`, 64 stages)**: at most one neural training or tiled inference stage runs on the GPU at a time.
- **All-CPU lock (`all_cpus=True`, 25 stages)**: full-machine multi-core stages (`frame-calibrate`, `frame`, `find-boot-labels`, and the 22 `warp-<S>` stages) do not contend with other CPU stages.

```mermaid
flowchart TD
    fetch["fetch (Google Drive raw scans)"] --> render["render-S (22 series, 300 DPI / RGB)"]
    refdata["refdata (DataSF parcels, streets, zoning, parks, NPS)"] --> placeref["place-reference (today.npz crossings)"]
    refdata --> today["today (current zoning districts)"]

    render --> framec["frame-calibrate (4-fold OOF -> artifacts/frame-calibration.json)"]
    framec --> framem["frame-model (2-seed FrameNet U-Net)"]
    render --> framem
    framem --> frame["frame (cut frames, corners, interior blocks)"]

    frame --> findbootm["find-boot-model (Pass-1 FindNet on 36 hand crops)"]
    findbootm --> findbootl["find-boot-labels (15 boot placements + 7 lot-labelled sheets)"]
    placeref --> findbootl
    refdata --> findbootl
    findbootl --> findm["find-model (Pass-2 scale-normalized FindNet)"]

    findm --> streets["streets-S (22 series: FindNet + skeleton crossings)"]
    frame --> streets
    streets --> warp["warp-S (22 series: stitch-then-fit + coupled TPS)"]
    placeref --> warp

    warp --> zpage["zonereader-page-S (14 line series, 4 ft/px grid)"]
    zpage --> zlots["zonereader-lots-S (April 2000 parcel graph)"]

    inknet["zonereader-inknet (100% synthetic 6-ch InkNet)"] --> boundary["zonereader-boundary (4-fold WallMapNet on 2000)"]
    zlots --> boundary
    inknet --> codenet["zonereader-codenet (4-fold ZoneSpotter + ArrowNet)"]
    warp --> codenet

    boundary --> wallgrid["zonereader-wallgrid-S (14 line series, 4-quarter 2D grids)"]
    inknet --> wallgrid
    wallgrid --> walls["zonereader-walls-S (CPU: wall-split sub-parcels + 26-feat log-odds)"]
    codenet --> cscore["zonereader-codenet-score-S (14 line series)"]
    inknet --> cscore
    walls --> lassem["zonereader-assemble-S (sub-parcel BHC + temporal walls)"]
    cscore --> lassem

    warp --> patm["zonereader-pattern (4-fold PatternNet, 1921-1948)"]
    streets --> patm
    patm --> patinf["zonereader-pattern-infer-S (4 pattern series)"]
    patinf --> passem["zonereader-assemble-S (pattern Potts MRF + temporal)"]

    lassem --> zpub["zonereader-publish-S (14 zoning series to parcels/districts)"]
    passem --> zpub
    refdata --> zpub

    warp --> pubtiles["publish-S (22 series: ink and paper PMTiles + review)"]
    zpub --> pubtiles
    zpub --> shared["shared (unified 15-era PMTiles + table.gz + cards.json.gz)"]
    today --> shared
```

### Series Inventory (22 Total)

| Family | Series | Count | Role in Site | Zone Reader |
|---|---|---:|---|---|
| **Fill-pattern zoning** | `1921`, `1929`, `1935`, `1948` | 4 | Zoning + paper tiles | `PatternNet` + Potts MRF |
| **Line-map zoning (single-PDF era)** | `1960`, `1964`, `1968`, `1972`, `1975`, `1980` | 6 | Zoning + paper tiles | `InkNet` + `WallMapNet` + `ZoneSpotter` + `ArrowNet` + BHC |
| **Line-map zoning (1980+ multi-layer)** | `1980-1990-zoning`, `1990-1996-zoning`, `1996-2000-zoning`, `2000-digital-zoning` | 4 | Zoning + paper tiles | Same line-map reader |
| **Line-map height** | `1980-1990-height`, `1990-1996-height`, `1996-2000-height`, `2000-digital-height` | 4 | Joined into period's zoning cards + paper tiles | Same line-map reader |
| **Special-use (`su`)** | `1980-1990-su`, `1990-1996-su`, `1996-2000-su`, `2000-digital-su` | 4 | Paper/ink tiles only | Not zone-read |

### Coordinate Reference Systems & Grids

- **Working CRS**: `EPSG:2227` (NAD83 / California State Plane Zone III, US survey feet).
- **City Solver Grid (`zonereader/grid.py`)**: `4.0 ft/px`, north-up, `11,900 × 9,825 px` (`47,600 × 39,300 ft`), top-left `(X0, Y1) = (5979300, 2124100)` ft.
- **Line-map Neural Grid**: `3.0 ft/px` (`InkNet`, `WallMapNet`, `ZoneSpotter` input, `ArrowNet` input). `ZoneSpotter` dense heads run at stride-2 (`6.0 ft/px`); `ArrowNet` dense heads run at stride-4 (`12.0 ft/px`).
- **Pattern-map Neural Grid**: `2.5 ft/px` canonical scale (`PatternNet`); citywide raster grid for multi-zone splitting is `8.0 ft/px`.
- **Published Web Tiles**: `EPSG:3857` (Web Mercator) WEBP PMTiles (`z11–18`) for scans and vector PMTiles (`z11–16`) for parcels/districts.

---

## 2. Summary of All Learned Models

Every model below is trained locally from scratch during `sfzmaps build` (zero external pretrained checkpoints).

| # | Model | Build Stage(s) | Architecture & Size | Input → Output | Training Data & Holdout | Primary Loss | Calibration |
|---|---|---|---|---|---|---|---|
| 1 | **FrameNet** | `frame-calibrate` → `frame-model` → `frame` | 5-level BN+ReLU U-Net + axial row/col strip context (`527K` params, `ch=[16,32,48,64,96]`, 2 final seeds, 4× flip TTA) | Canonical `384×512` 6-ch `[ink_mean, ink_max, ink_std, grad_hf, dy, dx]` → `96×128` 3 classes (`map`, `outside`, `removed block`) | 56 train / 24 test hand-labelled sheets across all 22 series | Ink-weighted soft-target CE + `0.25` macro SoftDice | 4-fold 1-seed OOF multiclass temp scaling + 2-param ink-conditioned logistic recalibration (git+DVC-tracked `artifacts/frame-calibration.json`) |
| 2 | **FindNet (Pass 1 & 2)** | `find-boot-model` → `find-boot-labels` → `find-model` | 5-level BN+ReLU U-Net (`1.23M` params, `ch=[16,32,64,128,128]`, RF `245×245 px`) | Native-res luminance `(1, H, W)` → 2 logits (`STREET`, `EDGE`) | Pass 1: 36 hand crops. Pass 2: 36 hand crops + 7 projected lot-labelled sheets (8 choose / 14 test held out with `122 px` buffer) | Unweighted joint NLL: dense BCE + log-space noisy-OR block-edge cut NLL | None needed (threshold `0.5` for skeleton; raw probs fed to `PatternNet`) |
| 3 | **InkNet (v5)** | `zonereader-inknet` | 4-level GN+SiLU U-Net + ASPP (`2.29M` params, RF `>700 ft`) | `3.0 ft/px` normalized ink `(1, H, W)` → 6 independent sigmoids (`code_text`, `other_text`, `zoning_border`, `block_line`, `arrow_shaft`, `arrow_tip`) | **100% synthetic tiles (`320×320`)** — zero real map pixels or hand labels | Masked ink-only `mean_c(BCE_c + SoftDice_c)` | None (feeds downstream models alongside raw ink) |
| 4 | **WallMapNet (v2)** | `zonereader-boundary` → `zonereader-walls-<S>` | 5-level GN+SiLU residual U-Net (`ch=[16,32,64,128,128]`) + learnable `InkNet` border logit shortcut | `3.0 ft/px` 4-ch `[raw, zbd, blk, txt]` → wall logit map | April 2000 parcel district borders on `2000-digital-zoning`, **4-fold quarter-held-out CV** | `BCEWithLogitsLoss` on length-invariant crossing score `0.5 max + 0.5 top3_mean` | 4-fold OOF Ridge Logistic Regression (`RIDGE=1.0`) over 26 border features (transferred to all 14 line series) |
| 5 | **ZoneSpotter (v4)** | `zonereader-codenet` → `zonereader-codenet-score-<S>` | 4-level GN+SiLU U-Net+ASPP (`6 ft/px` dense heads) → `RoIRotate (64×256)` → 36-bin 360° orientation head + `is_code` MLP + 2-layer causal 2D cross-attn Transformer Seq2Seq (`45`-token vocab) | `3.0 ft/px` 3-ch `[raw, text_all, zbd]` → oriented boxes, 360° upright angle, `is_code` logit, era-trie beam readings | 2-phase synthetic pretrain + fold-isolated `GlyphBank` + 6 human-audited datasets (`~3,086` rows before 25-ft dedup), **4-fold 16-leaf K-D tree CV** | Dense `BCE+Dice+OHEM` + SmoothL1 box/corner/ori + Seq2Seq CE + class-balanced `is_code` BCE + soft circular 36-bin ori CE | Nested 4-fold OOF sequence temp `tau_seq` + 6-param convex `L-BFGS-B` calibrator |
| 6 | **ArrowNet (v6)** | `zonereader-codenet` → `zonereader-codenet-score-<S>` | 5-level GN ResBlock U-Net (`width=24`, dilated bottleneck RF `>900 ft`, stride-4 output at `12 ft/px`) | `3.0 ft/px` 7-ch `[raw, 6 InkNet ch]` → `[tip_loc, tip_cls, src_dx, src_dy]` | **100% real-map crops**: 96 exhaustive crops + legacy tips, **4-fold 16-leaf K-D tree CV** | CenterNet focal (`α=2, β=4`) + disk focal BCE + `3.0 * SmoothL1` tail offset | Conditional-Bayes Platt scaling (`tau_ldr, b_ldr`) anchored to empirical map prevalence `~5.71%` |
| 7 | **PatternNet** | `zonereader-pattern` → `zonereader-pattern-infer-<S>` | 5-level BN+SiLU U-Net (`ch=[32,64,128,256,256]`, `Dropout2d=0.10`) | `2.5 ft/px` 3-ch `[lum, street_prob, edge_prob]` → 6 logits (`1R, 2R, C, LI, HI, U`) | 48 dense `400×400` hand-labelled area masks (12/era, 12/quarter), **4-fold quarter-held-out CV** | Pixel-weighted CE (`label_smoothing=0.02`, 0 on cross-zone streets/seams) | Softmax posteriors fused via temporal log-linear blend + contrast-sensitive Potts MRF |

---

## 3. Phase 1: Ingestion, Reference Data & Rendering

### `fetch` & `refdata`
- **`fetch`** (`src/sfzmaps/sources/drive.py`): mirrors the public San Francisco Planning archive Google Drive folder into `data/raw/`, rejecting HTML error responses and writing atomically.
- **`refdata`** (`src/sfzmaps/sources/datasf.py`): pages 5 public datasets (`acdm-wktn` parcels, `3psu-pn9h` street centerlines, `3i4a-hu95` current zoning, `gtr9-ntp6` Rec & Park properties, and NPS land tracts `GOGA`/`SAFR`/`PRES`), reprojects all geometries from `EPSG:4326` to `EPSG:2227`, and writes GeoParquet files to `data/ref/`.

### `render-<S>` (`src/sfzmaps/pages.py`, `src/sfzmaps/runner.py`)
- **PDFs** (`1921`, `1929`, `1935`, `1960–2000-digital`): rendered via pinned `poppler 26.10.0` (`pdftoppm -r 300 -gray -png`) to 8-bit single-channel grayscale PNGs (`~2.7 ft/px` on 1929–1975 large-format scans, `~4 ft/px` on 1980+ office copier scans, `~4.6–5.4 ft/px` on 1921).
- **1948 Atlas JPEGs**: kept as 8-bit RGB color PNGs. Open two-page spreads (`<A>-and-<B>.jpg`) where one companion sheet exists individually are split automatically by detecting the two outer rectangular contours and matching against the known companion sheet via 4,000-feature ORB + Lowe ratio (`0.75`) + RANSAC homography (`5.0 px`, requiring `>= 100` inliers and `max >= 3 * min`).

### `place-reference` (`src/sfzmaps/place/reference.py`)
Builds `data/placeref/today.npz` (reference street crossings in `EPSG:2227`) without hardcoded distance magic numbers:
1. **Endpoint clustering**: computes nearest-neighbor distance $`d_{\text{nn}}`$ across all street segment endpoints and chooses the merge radius `join_ft` via Otsu thresholding on $`\log(d_{\text{nn}} + 0.01)`$.
2. **Retired-street separation**: samples every inactive street segment every `10 ft`, computes its median distance $`d_{\text{med}}`$ to the nearest active street, and splits bookkeeping duplicates from genuinely retired historic streets via Otsu thresholding on $`\log(d_{\text{med}} + 1.0)`$.
3. Emits `"today"` crossings (degree `>= 3` active streets) and `"retired"` crossings (degree `>= 3` including `>= 1` genuinely retired street).

---

## 4. Phase 2: Learned Frame & Legend Cutter (`frame-calibrate`, `frame-model`, `frame`)

Files: `src/sfzmaps/frame/{layout,data,calibrate,learned,train,sumrect,corners,blocks,shape,decide,look,run}.py`, git+DVC-tracked `artifacts/frame-calibration.json`.

### Single-Stage `FrameNet` Representation & Training
1. **Canonical 6-channel page input (`384×512`)**: each page's Rec. 601 luminance (transposed to landscape if portrait, with output logits transposed back) is summarized into 6 physical channels: area-averaged ink `ink_mean`, block-max ink `ink_max` (preserving 1-px frame rules and box outlines), `2×` local ink standard deviation `ink_std`, `2×`-grid high-frequency spatial gradient density `grad_hf` (preserving thin scale bars and compass ticks), and canonical page-edge distances `dy_edge`, `dx_edge`.
2. **Calibration (`frame-calibrate`) vs. production training (`frame-model`)**: `frame-calibrate` runs 4 single-seed OOF folds (`OOF_SEED = 0`) across the 56 labelled training pages (`inputs/frame-labels/`, disjoint from 24 held-out test sheets in `inputs/frame-labels-test/`) to fit the 5 calibration scalars (`temperature`, `chances.ink`, `chances.frame_ink`) into the git-tracked, DVC-tracked (`cache: false`) artifact `artifacts/frame-calibration.json`. `frame-model` reads `artifacts/frame-calibration.json` and trains only the 2 production `FrameNet` seeds `(0, 1)` on all 56 pages (`527K` params, 5-level `3×3 Conv → BN → ReLU` U-Net `ch=[16, 32, 48, 64, 96]` with `AxialContext` row/column mean+max strip pooling and global pooling at `1/16` and `1/32` scales, `240` epochs, `AdamW`, `lr = 3e-3 → 1e-4` cosine, `wd = 3e-4`, batch `14`, H/V flips + border-padded mild affine jitter + ink gamma/scale jitter), minimizing ink-weighted soft-target cross-entropy plus `0.25 ×` ink-weighted macro SoftDice (evaluated with 4-way flip TTA and probability-averaged across the 2 seeds after temperature scaling):

```math
\mathcal{L} = \frac{\sum_{n,r,c} w_{n,r,c}\left(-\sum_{k=0}^{2} s_{n,k,r,c}\log p_{n,k,r,c}\right)}{\sum_{n,r,c} w_{n,r,c}} + 0.25\left(1 - \frac{1}{3}\sum_{k=0}^{2}\frac{2\sum w\,p_k s_k + 1}{\sum w\,(p_k + s_k) + 1}\right), \qquad w = 0.1 + \mathrm{mean}(1 - \mathrm{lum})
```

### Calibration & Structured Geometric Cutting
- **4-fold OOF calibration**: interleaved 4-fold out-of-fold logits fit (a) a pooled multiclass temperature $`T`$ minimizing NLL over `200,000` ink-sampled pixels/sheet, and (b) two 2-parameter ink-conditioned logistic recalibrators $`c(q) = \sigma(b_0 + b_1 \mathrm{logit}(\mathrm{clip}(q, 10^{-4}, 1-10^{-4})))`$ on 100 ink-weighted bins: one for `P(cls != 0 | p1+p2, ink)` and one for `P(cls == 1 | p1, ink)`.
- **Single-map geometric decoding**:
  1. **Coarse-to-fine rotated maximum-sum rectangle (`sumrect.fit`)**: defines cell log-odds $`L = \log((P_0 + P_2)/P_1)\cdot f_{\text{page}}`$ (weighted by on-page area fraction $`f_{\text{page}}`$) on a rotated lattice $`\phi \in (-45^\circ, 45^\circ]`$. Runs exact $`O(R^2 C)`$ Kadane/prefix-sum maximum-sum rectangle across angles at patch resolution, refines by halving cell size down to `1×1 px` with alternating 1-D coordinate ascent over the 4 sides, and switches at page-pixel resolution to ink-blended log-odds $`c = \mathrm{ink}\cdot c_{\text{ink}}(p_1) + (1-\mathrm{ink})\cdot p_1`$ so dark printed border bars are trimmed while blank interior paper is kept.
  2. **Corner geometry (`corners.decide`)**: each framed corner independently selects among `square`, axis-aligned legend `box` $`(A\times B)`$, or circular `rounded` fillet ($`a + b + \sqrt{2ab} < r`$) minimizing removed log-odds, constrained by `1.5×` training bounds.
  3. **Interior block removal (`blocks.py`)**: 8-connected components of $`p_2 > 0.5`$ (`>= 50 px`) are fitted by both a frame-aligned rotated rectangle and a 5-DOF ellipse (bounded to `1.5×` training maxima), greedily accepted while ink-weighted gain $`-\sum (1-\mathrm{lum})(p_0 - p_1 - p_2) > 1000`$.
- **Multi-map pages (`maps > 1`)**: pixelwise decision at `p1 + p2 > 0.5`, keeping the `maps` largest 8-connected interior components.

---

## 5. Phase 3: Two-Pass Street-and-Block Finder (`find-*`, `streets-<S>`)

Files: `src/sfzmaps/find/{model,losses,cuts,drawn,streetlabels,lotlabels,boot,train,read}.py`, `src/sfzmaps/place/streets.py`.

### Breaking the Bootstrap Cycle
`FindNet` benefits enormously from training on full placed sheets (for real print-scale normalization `resize=True` and dense projected parcel/street supervision on 7 full sheets across `1980-1990` and `2000`), but placing sheets requires street crossings extracted from `FindNet`. A two-pass DAG breaks this cycle cleanly with zero pre-cached weights:
1. **`find-boot-model`**: trains Pass-1 `FindNet` solely on the **36 hand-labelled training crops** (`inputs/find-labels/train/`, spanning `hatched-grey`, `hatched-colour`, `lined-grey`, and `lined-1bit`) at native resolution (`--no-resize`).
2. **`find-boot-labels`**: runs Pass-1 `FindNet` + transforms-only placement (`write_rasters=False`) on 15 `BOOT_SERIES`, then projects parcel-block and street-corridor ground truth onto 7 `TRAIN_SHEETS` (`2000-digital-zoning/{p01,p05,p07,p11}`, `2000-digital-height/p07`, `2000-digital-su/p10`, and `1980-1990-zoning/p07`) into `data/find/labels/`.
3. **`find-model`**: trains the production Pass-2 `FindNet` (`all-pieces`) on all 36 hand crops + 7 lot-labelled sheets with scale-normalized resizing (`resize=True`), strictly excluding all 8 `choose` and 14 `test` held-out crops plus a `122 px` receptive-field halo in world coordinates across every overlapping era.

### Architecture & Joint Probabilistic NLL Loss

**Architecture (`FindNet`)**: 5-level `3×3 Conv → BN → ReLU` U-Net (`1,227,250` params, channels `[16, 32, 64, 128, 128]`, analytical reach `122 px` = `245×245` receptive field). Takes native luminance `(1, H, W)` and outputs 2 independent logits: `STREET` and `EDGE` (block outline).

**Soft street weights**: on projected lot-labelled sheets, rays cast normal to DataSF street centerlines estimate the pooled empirical street half-width survival function $`S(d) = P(\text{half-width} > d)`$. Non-block pixels receive label `STREET = 1` with soft weight $`w^{\text{st}} = S(d) \in (0, 1]`$ (`NOT_STREET = 0` gets $`w = 1`$; Golden Gate Park and the Presidio are masked `UNKNOWN`).

**Noisy-OR cut-statement NLL**: because boot placements carry positional error $`\sigma_{\text{px}} = \sqrt{(\text{miss}_{\text{p50}}/1.1774)^2 + (4/(\sqrt{12}\cdot\text{ft/px}))^2}`$, exact block-edge pixels on projected sheets are uncertain. Each 4-neighbor block/non-block boundary emits a 1-px-wide cut $`c`$ extending $`\pm\lceil 4\sigma_{\text{px}}\rceil`$ px with Gaussian positional prior $`\pi_i = \exp(-t_i^2/(2\sigma_{\text{px}}^2))`$. Cuts with zero ink (`lum < 0.5`) are dropped (`drawn.py`) so blank margins are never mis-labelled. The probability that an edge crosses cut $`c`$ is exact noisy-OR (computed in float64 log-space for numerical stability):

```math
P(\text{crosses}_c) = 1 - \prod_{i \in c}\bigl(1 - \pi_i \sigma(z^{\text{ed}}_i)\bigr) = \sum_{i \in c} \pi_i p_i \prod_{j < i}(1 - \pi_j p_j)
```

**Total loss**: no focal weights or hand-tuned head multipliers — one unweighted joint NLL normalized by total statement count $`S = \sum w^{\text{st}}_x + |\mathcal{E}_{\text{dense}}| + \sum w_c`$:

```math
\mathcal{L}_{\text{NLL}} = \frac{1}{S}\left[\sum_{x} w^{\text{st}}_x \mathrm{BCE}(z^{\text{st}}_x, y^{\text{st}}_x) + \sum_{x \in \mathcal{E}_{\text{dense}}} \mathrm{BCE}(z^{\text{ed}}_x, y^{\text{ed}}_x) + \sum_{c \in \mathcal{C}} w_c \bigl(-\log P(\text{crosses}_c)\bigr)\right]
```

**Training recipe**: `3,000` steps, batch `16` (`4` tiles per era), `256×256` tiles, AdamW (`max_lr = 2e-3`, `wd = 1e-4`), `OneCycleLR(pct_start = 0.3)`, quarter-turn rotations, scale resampling across real placed sheet scales, and synthetic print-and-scan degradation (blur, contrast shift, 1×1/2×2 dust specks, Gaussian grain).

### Crossing Extraction (`streets-<S>`)
1. Runs tiled `FindNet` (`TILE = 1024`, `CONTEXT = 128`) over every unique map sheet.
2. Thresholds `p_street > 0.5`, fills small enclosed lettering holes via Otsu on $`\log(\text{area})`$, computes L2 Euclidean distance transform (`half`), and extracts the 1-px medial axis via `skimage.morphology.skeletonize`.
3. Builds an 8-connected `SkeletonGraph` (Kruskal MST pruning of degree-`≥3` cliques), iteratively prunes dead-end spurs shorter than local street width `2 * max(half)` until convergence, merges adjacent junctions closer than local street width via union-find, and emits every crossing with `≥ 3` outgoing arm vectors into `data/streets/<S>/<sheet>.npz`.

---

## 6. Phase 4: Unified Stitch-Then-Fit & Coupled Crossing-TPS Warp (`warp-<S>`)

Files: `src/sfzmaps/place/{join,warp}.py`, `src/sfzmaps/warp.py`.

Every one of the 22 series runs the exact same unified pipeline — stitching all sheets together first, then placing the joined mosaic onto `today.npz`, then jointly warping all sheets with coupled world + seam constraints.

### Steps 0–1: Working Scale & Pairwise Rotation EM
- **Step 0**: dilates street skeletons to local median width and downsamples to `3` working px per street width (`d_base`), giving mixed-DPI sheets their own `d_s` when both page height and street width diverge `> 20%`.
- **Step 1**: computes edge-faded 2-D FFT power spectra on every neighbor pair in `inputs/sheet_neighbours.csv`, resamples $`\sqrt{P}`$ onto log-polar $`(\rho, \theta)`$ (`0.5°`, `0.005` log-scale), ring-normalizes by angular median, and correlates across `±60°` / `0.80×–1.25×`. Global sheet turns solve a curvature-weighted Gaussian-vs-uniform EM on the graph incidence matrix (`solve_turns`), with 1-D log-lift consensus rescuing conflicted sheets.

### Step 2: Coarse Grid Anchoring & Continuous Bayesian Rotation Fusion

**`CityIndex`**: sets block spacing $`d_{\text{block}} = \mathrm{median}(\text{NN distance in today.npz})`$ (~220–260 ft), $`r_{\text{in}} = \sigma_{\text{ft}} = d_{\text{block}}/3`$, and measures the empirical null hit rate $`p_0`$ on `today.npz`.

**Unclipped Gaussian-vs-Uniform GLRT**: for $`N`$ crossings with $`n_{\text{in}} = |\lbrace d_i < r_{\text{in}} \rbrace|`$ and $`\hat{p} = n_{\text{in}}/N > p_0`$:

```math
\mathrm{LLR}_{\text{bin}} = n_{\text{in}}\log\frac{\hat{p}}{p_0} + (N - n_{\text{in}})\log\frac{1 - \hat{p}}{1 - p_0}, \qquad \hat{\sigma}^2 = \max\!\left(\frac{\sum_{d_i < r_{\text{in}}} d_i^2}{\max(2n_{\text{in}} - 4,\, 2)},\; (0.05\,d_{\text{block}})^2\right)
```

```math
\mathrm{LLR}_{\text{fwd}} = \max\!\left(0,\; \mathrm{LLR}_{\text{bin}} + n_{\text{in}}\left[\log\!\left(\frac{r_{\text{in}}^2}{2\hat{\sigma}^2}\right) - 1\right]\right)
```

The spatial term is intentionally **unclipped** when negative so uniform random hits on dense periodic grids cannot inflate $`\mathrm{LLR}`$.

**Bidirectional F1-weighted ranking**: projects `today.npz` crossings inside the candidate sheet's mask to compute reverse recall $`\mathrm{hit}_{\text{rev}}`$ and ranks candidates by $`\mathrm{score} = \mathrm{LLR}_{\text{fwd}} \cdot \frac{2\,\mathrm{hit}_{\text{rev}}}{\mathrm{hit}_{\text{fwd}} + \mathrm{hit}_{\text{rev}}}`$, stopping sparse/coastal sheets from sliding onto dense interior grids. A Tier-2 local chamfer probe (`±3.5 d_block`) around the top 3 distinct ICP basins breaks `±1–2` block periodic-grid aliasing.

**1-D Bimodal Student-t + Gaussian MAP Rotation Fusion (`anchor_rs`)**: for each anchored sheet, computes the Cramér-Rao ICP rotation uncertainty from matched lever arm $`r_{\text{lever}}`$ (`lever_ft`), inlier median residual $`d_{\text{inlier}}`$, overall median residual $`d_{\text{med}}`$, and effective independent crossing groups $`n_{\text{eff}} = \max(n_{\text{in}}/16, 1)`$:

```math
\sigma_{\text{pos}} = \frac{\max(d_{\text{inlier}},\; 0.5\,d_{\text{med}},\; 0.05\,d_{\text{block}})}{\sqrt{2\ln 2}}, \qquad \sigma_{\text{icp}} = \sqrt{\left(\frac{\sigma_{\text{pos}}}{\max(r_{\text{lever}}\sqrt{n_{\text{eff}}},\, d_{\text{block}})}\right)^2 + (0.12^\circ)^2}\cdot\sqrt{1 + \left(\frac{4}{n_{\text{eff}}}\right)^2}
```

Fuses Step-1's heavy-tailed Student-t prior ($`\nu = 5`$, scale $`s_{\text{step1}}`$) with ICP's Gaussian likelihood ($`\sigma_{\text{icp}}`$) by exact majorization-minimization of the bimodal 1-D NLL (initialized from both modes $`u_0 \in \lbrace 0, \delta \rbrace`$):

```math
\mathrm{NLL}(u) = \frac{\nu + 1}{2}\log\!\left(1 + \frac{(u - \delta)^2}{\nu\, s_{\text{step1}}^2}\right) + \frac{u^2}{2\,\sigma_{\text{icp}}^2}
```

### Steps 3–6: Mosaic Stitching & Student-t Anchor-Consensus Global Affine

**Steps 3–4**: builds 2-D shift surfaces per neighbor edge using both overlapping `lines` (`phase_corr × street_agree × depth_weight`) and abutting 2-channel `frontier` NCC, prunes contradicted `today.npz` priors, solves 2-phase Gaussian-vs-uniform translation EM + 2-D map consensus, and re-reads sub-pixel MAP peaks.

**Step 5 (`solve_held`)**: runs 3 rounds of mutual-nearest full-resolution crossing matching across overlapping edges and jointly optimizes linearized 4-DOF similarities per sheet with EM outlier rejection.

**Step 6 (Global World Placement)**: lifts all group crossings into the mosaic frame, runs coarse-to-fine similarity ICP + bounded Huber-IRLS 6-DOF affine, and (when `>= 4` anchored sheets exist) fits a **Student-t ($`\nu = 3`$, $`\sigma_a = 0.25\,d_{\text{block}}`$) anchor-consensus 6-DOF global affine** to Step-2 sheet anchor centers (`_fit_anchor_global_affine`), selecting between candidates by joint Bayesian log-posterior:

```math
\log P(A) = \mathrm{LLR}_{\text{GLRT}}(P_{\text{all}}) - \sum_s w_s \frac{\nu + 1}{2}\log\!\left(1 + \frac{\lVert A(p_{m,s}) - p_{w,s}\rVert^2}{\nu\,\sigma_a^2}\right) - 75\left(\frac{\log(\sigma_1/\sigma_2)}{0.025}\right)^2
```

This prevents 1–2% citywide scan anisotropy from aliasing Chinatown or the Sunset onto neighboring periodic blocks.

### Step 7: Coupled Affine & Sparse Discrete Thin-Plate Spline (`place/warp.py`)

**1. Bounded anisotropic un-stretch**: on sheets with `>= 40` crossings and initial median misfit `>= 0.18 d_block`, evaluates a `7×5` local chamfer FFT grid (`ax ∈ [0.94, 1.06]`, `ay ∈ [0.96, 1.04]`), accepting only if chamfer improves `>= 1.25×` without lowering bidirectional F1.

**2. Joint Huber-IRLS coupled affine**: solves a `(3m × 3m)` linear system for all $`m`$ sheets simultaneously over 4 tightening mutual-NN schedules (search radius capped at `0.48 d_block` to block parallel-street aliasing), weighting world ties `1.0`, real crossing seam ties `3.0`, and virtual border ties up to `1.5` on sparse edges (`< 5` real ties).

**3. Coupled sparse discrete Thin-Plate Spline**: equips each sheet with a uniform bilinear residual grid at spacing $`\mathrm{sp} = \max(100\text{ px},\; 3.0\,d_{\text{block}}/\text{ft/px})`$ (~3 city blocks per cell, 1-cell border pad) and solves Easting and Northing via sparse LU (`scipy.sparse.linalg.splu`) over 3 IRLS stages (`rad / d_block ∈ {0.25, 0.18, 0.16}`, Tukey cutoff `c / d_block ∈ {0.16, 0.13, 0.115}`):

```math
\min_{\boldsymbol{\delta}} \sum_{(s,i)\in\mathcal{W}} w_{\text{Tukey}}(r_{si})\,\lVert f_s(p_{si}) - q_{si}\rVert^2 + 4.0\sum_{e\in\mathcal{S}} w_{\text{Huber}}(r_e)\,\lVert f_a(p_a) - f_b(p_b)\rVert^2 + \lambda_{\text{bend}}\lVert\mathbf{B}\boldsymbol{\delta}\rVert^2
```

where $`\mathbf{B} = [\mathbf{D}_{xx};\,\mathbf{D}_{yy};\,\sqrt{2}\mathbf{D}_{xy}]`$ is the exact discrete biharmonic bending operator (`lam_bend = 2.0`) and $`w_{\text{Tukey}}(r) = (1 - (r/c)^2)^2\mathbf{1}[r < c]`$. Redescending Tukey weights give **zero pull** to individual historic streets that moved or disappeared, preserving historic geometry.

**4. Foldover check & raster export**: inverts each sheet's TPS via damped Newton onto a `50 px` `correction.npz` grid, asserts **strictly positive Jacobian determinant** at all 4 corners of every forward and inverse cell, and runs `gdalwarp -tps` to emit RGBA `warped.tif` (transparent paper, premultiplied ink) and `warped_paper.tif` (cream-tinted `RGB(245, 240, 229)` on 1-bit scans, native RGB on 1948, floating interior cutouts filled with paper, dark border slivers peeled).

---

## 7. Phase 5: Zone Reader Grid, Sheet Filtering & Parcel Graph

Files: `src/sfzmaps/zonereader/{paths,grid,page,lots,table}.py`, `src/sfzmaps/inputs.py`.

- **Sheet filtering (`paths.sheet_names`)**: combined scan PDFs for `1964`–`1980` bundle height, special-use, and setback sheets alongside zoning sheets (e.g. `28` total pages in `1972`/`1975`/`1980`, of which only `13` are zoning). `sheet_names(series)` filters placed sheets through `inputs/page_kinds.csv` (`map_type == "height"` for height series, `"zoning"` for zoning series) and excludes `inputs/<S>/duplicate_scans.csv` so height-limit lines never contaminate zoning wall maps.
- **Spatial cross-validation partitions (`grid.py`)**:
  - **4 Quarters (`nw`, `ne`, `sw`, `se`)**: split at the median April 2000 parcel centroid `(6000180.82, 2101727.49)` ft; used by `WallMapNet`, border calibration, `PatternNet`, and `assemble`.
  - **16-Leaf Spatial K-D Tree (`f0..f3`, 4 leaves/fold)**: alternating X/Y cuts snapped into empty gaps (`<1%` of audited boxes cross cuts), balancing dense downtown/SoMa against outer neighborhoods; used by `ZoneSpotter`, `ArrowNet`, and `GlyphBank`.
- **Parcel graph (`zonereader-lots-<S>`)**: rasterizes the `153,292` April 2000 DataSF parcels (`inputs/zoning-2000/april2000.geojson.gz`) onto the `4.0 ft/px` city grid largest-first (`lot`), grows every street pixel to its nearest parcel via Euclidean distance transform (`grown`), and extracts every 4-connected `(a < b)` neighbor pair with `touching` pixel count (both pixels inside lots) and `street` pixel count (at least one pixel in street). Only `2000-digital-zoning` and `2000-digital-height` carry ground-truth codes; all other 16 series receive identical geometry with blank codes.

---

## 8. Phase 6: Line-Map Models (`1960`–`2000` Zoning & Height)

### 8.1 `InkNet` (`zonereader-inknet`, `codenet/inknet.py`)
- **Purpose**: separates scanned line-map ink at `3.0 ft/px` into **6 non-mutually-exclusive sigmoid channels** (`code_text`, `other_text`, `zoning_border`, `block_line`, `arrow_shaft`, `arrow_tip`) with **zero real-map training labels**, preventing any cross-fold or cross-era leakage.
- **Architecture**: 4-level GroupNorm+SiLU U-Net (`width = 24`, channels `24→48→96→192`) + stride-16 residual ASPP (`1×1`, `3×3 d=2`, `3×3 d=4`), `~2.29M` params, receptive field `> 700 ft`. GroupNorm eliminates synthetic-vs-real BatchNorm statistic shift.
- **Synthetic generator (`make_synth_tile`)**: renders `320×320` tiles inside a `512×512` rotated canvas containing street/alley/diagonal/dashed grids, 3–6 thick zoning walls (stairs, micro-stairs, enclosed boxes), 18 system TTF + Hershey fonts with shear/stacking and explicit **text-on-border collisions** (so `InkNet` keeps *both* `code_text` and `zoning_border` active where text crosses a wall), and straight/Bézier/polyline leader arrows with circle/triangle/V tips. **Crucial anti-shortcut rule**: all 6 layers are uniformly binarized (`> 110`) *before* compositing and applying multi-era optics (1-bit, resampled AA, Gaussian PSF blur, dropouts, speckle), removing any rasterizer-antialiasing cue.
**Loss & training**: masked strictly to ink pixels $`M = (x > 15/255)`$:

```math
\mathcal{L}_{\text{InkNet}} = \frac{1}{6}\sum_{c=0}^{5}\bigl(\mathrm{BCE}_c(p_c, y_c; M) + \mathrm{SoftDice}_c(p_c, y_c; M)\bigr)
```

Trained `2,400` steps, batch `10`, AdamW (`lr = 2e-3 → 3e-5`). At inference, sheets are per-sheet `p01..p90` normalized and tiled (`384 px`, `64 px` overlap, 2-D raised-cosine taper).

### 8.2 `WallMapNet`, Wall-Split Sub-Parcels & 26-Feature Calibration (`zonereader-boundary`, `zonereader-wallgrid-<S>`, `zonereader-walls-<S>`)
Files: `zonereader/boundary/{model,cuts,train}.py`, `zonereader/{wallgrid,sublots,walls}.py`.

**Architecture (`WallMapNet`)**: 5-level stride-16 GroupNorm+SiLU residual U-Net (`ch=[16,32,64,128,128]`) at `3.0 ft/px` taking 4 channels `[raw, x_zbd, x_blk, x_txt]`. A learnable residual shortcut initializes at `InkNet`'s border map:

```math
z_{\text{out}} = \mathrm{head}(h) + \gamma\,\mathrm{logit}\!\bigl(\mathrm{clip}(x_{\text{zbd}}, 0.02, 0.98)\bigr), \qquad \gamma_0 = 0.5
```

**4-fold quarter-held-out training**: trained strictly on `2000-digital-zoning` April 2000 parcel borders (`says = (code[a] != code[b])`), sampling up to 8 crossings/pair (`±16 ft` into parcels; across-street pairs `≤ 350 ft`; negative crossings verified `>= 14 ft` away from any positive/unknown border). Uses a **length-invariant crossing logit** so wide avenues aren't biased toward high max-noise spikes:

```math
z_{\text{seg}} = 0.5\max(z) + 0.5\,\mathrm{mean}(\mathrm{top3}(z)), \qquad \mathcal{L} = \mathrm{BCEWithLogits}(z_{\text{seg}}, \mathrm{says})
```

Trained `1,000` steps/fold (EMA `0.992`, `384×384` crops) with cross-era stroke thinning, synthetic text-over-wall occlusions, local `zbd→blk` elliptical dropout gaps, and 10% InkNet channel dropout.

**Persisted 2D wall grids (`zonereader-wallgrid-<S>`, `wallgrid.py`)**: per-quarter inference tiles (`1024 px`, `128 px` halo) are blended onto the `4 ft/px` city grid weighted by `local_ink_density^4` and persisted as lossless uint8 PNGs (`wall_{q}.png`, `mapped.png`). Separating GPU wall-grid inference from CPU sub-parcel splitting and scoring keeps downstream geometry/calibration iteration GPU-free.

**Wall-split sub-parcels (`sublots.py`)**: before graph assembly, each line series composes a strictly out-of-fold 2D wall grid (`wall_grid_oof[px in q] = wall_grid_q`) and proposes candidate interior cuts on any parcel whose 1-px eroded interior is separated by `WallMapNet` (`p >= 0.50`, exact Bayes boundary, 1-px closing to bridge single-pixel text gaps; `2×2 px` grid-resolution floor) using multi-source Dijkstra (`cost = 1 + 100 * wall^2`) so candidate cuts track exact wall-probability crests. Each candidate interior cut extracts 12 continuous physical features (cut `WallMapNet` logits/fraction, log min-basin area, logit share, log min-basin EDT radius, log thickness-to-length aspect ratio, log cut length, and 3 citywide 2D enclosure indicators computed strictly from each quarter's own held-out `wall_grid_q` so zero information leaks across `QUARTER_SPLIT`). A **4-fold quarter-held-out class-balanced Ridge logistic `SplitCalibrator`** (`split_weights.npz`, trained on `2000-digital-zoning` `'/'` split-zoned vs single-zone parcels and transferred to all other line series) scores each cut's log Bayes factor $`\log\frac{P(x\mid\text{split})}{P(x\mid\text{artifact})}`$ and iteratively merges any cut below the exact equal-prior Bayes boundary (`lo < 0.0`), rejecting thin warp-offset perimeter skins without hand-tuned area, share, or radius thresholds. Surviving basins are intersected with the parent polygon (`>= 99%` area conservation, zero holes, exact outer DataSF edges) to produce `sublots.npz` and `subtable.parquet`.

**26-feature logistic calibration & sub-parcel edge scoring (`walls.py`)**: each quarter fits Ridge Logistic Regression (`RIDGE = 1.0`, Newton's method) strictly on the other 3 quarters' unsplit single-zone April-2000 parcel pairs (`known == True`), extracting 13 base features split into touching vs across-street (`13 × 2 = 26` features): intercept, `has_cross`, logit mean/median `seg_max`, logit mean `top3`, `frac50`, street flag, plus **6 multiscale 2D connected-component enclosure indicators** (`lot_reg[a] != lot_reg[b]` at wall thresholds `{0.12, 0.25, 0.45}` × morphological closing radii `{0, 2}`). Those `(4, 26)` weights then score every line series' **wall-split sub-parcel graph** (`walls_{q}.npz`), naturally assigning strong wall log-odds across interior cuts and decoupling neighbors on opposite sides of split lots. Unmapped sheet-gap borders stay `NaN` through temporal blending, then receive `UNREAD_ODDS = 10.0`.

### 8.3 `ZoneSpotter` (`zonereader-codenet`, `zonereader-codenet-score-<S>`)
Files: `zonereader/codenet/{model,spotter_model,spotter_train,spotter,infer,calibration,data,glyphbank,synth}.py`.

- **Dense detector**: takes 3-ch `[raw, text_all, zbd]` at `3.0 ft/px` → stride-2 stem (`6.0 ft/px`) → 4-level GroupNorm+SiLU U-Net + ASPP (RF `> 1,400 ft`) → 8 dense channels (`box_logit`, `core_logit`, `(dx, dy)/200 ft`, `log(w/260)`, `log(h/95)`, and 180° box axis `(cos 2θ, sin 2θ)`). Inference averages 4-way 90° equivariant TTA and pools connected components of `(p_core > thr) & (p_box > thr)` into oriented box proposals.
- **2-step upright `RoIRotate` + 360° orientation + 2D-Attention Seq2Seq**:
  - Warps `[raw, text_all, in_box_mask]` proportionally to `(3, 64, 256)` + `u1` features to `(32, 32, 128)` → shared ResNet encoder producing `512` 2D spatial tokens `(8×64, dm=256)` with 2D sin/cos positional embeddings.
  - **`roi_ori_head`**: predicts **36 circular 10° bins** (`[-180°, +170°]`) + 36 sub-bin `±5°` residuals. Step 1 predicts `Δθ` on the 180° proposal, smoothly rotates & swaps `(w, h)` via $`(w\cos^2\Delta + h\sin^2\Delta,\, w\sin^2\Delta + h\cos^2\Delta)`$, and Step 2 re-crops the upright RoI once.
  - **`is_code_head`**: spatial-pyramid MLP scoring whether the crop is a true zoning/height code vs street name/block number.
  - **Sequence decoder**: 2-layer causal Pre-LN 2D cross-attention Transformer (`dm=256, nhead=8, dff=512`, `45`-token char vocab, `MAX_DEC_STEPS = 28`).
- **Constrained era-trie decoding**: compiles every valid zoning code for the series' year from `docs/research/zoning-districts.csv` (plus `NAMED_NCDS` for `year >= 1987` and printed aliases like `<name> NCD` / `CR NC`) or Article 2.5 height codes into a flat prefix trie `EraTrie`. Runs **KV-cached trie-constrained beam search (`beam = 6`, `top_fin = 12`)** alongside unconstrained greedy decoding, marginalizes printed spelling aliases via exact `logaddexp`, and computes per-token log-likelihood `ll_tok` and OOV gap `seq_llr = clip(top_ll - free_ll, -20, 0)`.
**Training & 4-fold nested OOF calibration**: 2-phase purely synthetic pretraining (up to `2,700` strip warm-up steps + `900` full-scene steps), followed by 4-fold K-D tree fine-tuning (`1,000` steps/fold, EMA `0.995`) mixing real audited boxes from 6 committed datasets (`ocr_training_boxes.csv`, `code_crops.csv`, `leader_arrows.csv`, `label_fixes.csv`, `codecheck_answers.json`, `labeler_answers.json`), fold-isolated real `GlyphBank` composites, and OOV distractors under the 10-term multi-task loss:

```math
\mathcal{L} = \mathcal{L}_{\text{box}} + \mathcal{L}_{\text{core}} + 2.5\mathcal{L}_{\text{off}} + 3.0\mathcal{L}_{\text{size}} + 2.5\mathcal{L}_{\text{ori}} + 2.5\mathcal{L}_{\text{corner}} + 2.5\mathcal{L}_{\text{seq}} + 0.75\mathcal{L}_{\text{seq,aux}} + 1.0\mathcal{L}_{\text{code}} + 1.0\mathcal{L}_{\text{roi-ori}}
```

Nested 4-fold OOF calibration (`calibration.py`) fits sequence temperature `tau_seq`, optimal detection threshold `prob_thr`, and a 6-parameter convex `L-BFGS-B` calibrator for $`P_{\text{cal}}(\text{code}\mid x) = \sigma(w_{\text{det}} z_{\text{det}} + w_{\text{code}} z_{\text{code}} + w_{\text{llr}} s_{\text{llr}} + w_{\text{tok}} s_{\text{tok}} + w_p \log p_{\text{top1}}(\tau_{\text{seq}}) + b)`$ (where $`s_{\text{llr}}`$ is `seq_llr` and $`s_{\text{tok}}`$ is `ll_tok`), followed by physical OBB NMS.

### 8.4 `ArrowNet` (`zonereader-codenet`, `zonereader-codenet-score-<S>`)
File: `src/sfzmaps/zonereader/codenet/arrow.py`.

- **Architecture**: translation-equivariant GroupNorm ResBlock U-Net (`width = 24`, dilated stride-32 bottleneck RF `> 900 ft`) taking **7 channels at `3.0 ft/px`** (`[raw, 6 InkNet ch]`, `256×256` tiles with `96 px = 288 ft` overlap) and decoding to **stride-4 (`12.0 ft/px`)** 4-channel dense outputs: `[tip_loc, tip_cls, src_dx, src_dy]` (tail offset scaled by `200 ft`).
- **Training**: 100% real-map crops (96 exhaustive crops in `arrow_crops.csv` + masked-disk legacy arrow tips), 4-fold K-D tree CV (`850` steps/fold, 360° rot, scale `[0.86, 1.14]`, InkNet arrow dimming), minimizing CenterNet focal (`α=2, β=4, σ=18 ft`) + disk focal BCE (`r<=18 ft`, `18..36 ft` ignore ring) + `3.0 * SmoothL1(src_dx, src_dy)`.
- **Calibration & multi-arrow assignment**: 4-way TTA + `3×3` local-max decoding (`36 ft` NMS, `3×3` union logit `z_union`), calibrated via conditional-Bayes Platt scaling anchored to the empirical map leader prevalence (`~5.71%`). Each detected tip's traced tail `(tip + offset)` is assigned to its single nearest kept `ZoneSpotter` code OBB within `40 ft`, storing up to **3 arrows per code** (supporting single, dual, and triple leader arrows).

---

## 9. Phase 7: Fill-Pattern Zone Model (`1921`–`1948`)

Files: `src/sfzmaps/zonereader/pattern/{model,data,train,infer,split}.py`.

- **Classes**: 6 historic fill patterns `("1R", "2R", "C", "LI", "HI", "U")` (First Residential, Second Residential, Commercial, Light Industrial, Heavy Industrial, Unrestricted).
- **Architecture & inputs (`PatternNet`)**: 5-level `BN + SiLU` U-Net (`ch=[32,64,128,256,256]`, `Dropout2d(0.10)` on deepest 3 encoder blocks) at canonical `2.5 ft/px` taking 3 channels: `[lum, street_prob, edge_prob]` where `street_prob` and `edge_prob` come from `FindNet` (with `street_prob` denoised to components backed by `>= 2` detected crossings and `edge_prob` max-pooled on downsample so 1-px ridges never blur away).
- **Training**: 4-fold quarter-held-out CV over **48 human-verified `400×400` dense area masks** (`inputs/hand-labels-training/pattern_areas/`, 12/era, 12/quarter) stamped onto full canonical sheets for real context, with full **360° continuous rotation** (critical because `HI` hatching runs parallel and `LI` runs 45° to local street grids), soft class balancing ($`p_c \propto n_c^{0.35}`$, `U` capped at `6%`), synthetic text-knockout banners, and pixel-weighted cross-entropy (`1.0` block interiors, `0.5` same-zone streets, `0.0` cross-zone streets and 2-px seams).
**Inference & Contrast-Sensitive Potts MRF (`pattern/infer.py`)**: 4-way 90° TTA pooled onto April 2000 parcels weighted by `clip(1 - street, 0.10, 1.0) * clip(ink_dens / 0.04, 0.15, 1.0)` (also saving `8.0 ft/px` `class_grid.png` / `conf_grid.png`). After uncertainty-gated temporal blending (§10.2), touching parcels are smoothed by a Potts MRF solved via alpha-expansion:

```math
E(\mathbf{c}) = \sum_i \bigl(-\log p_i(c_i)\bigr)\,w_i + \sum_{(a,b)\in\mathcal{E}_{\text{touch}}} \beta\,\mathrm{clip}\!\left(\sqrt{\frac{n^{\text{touch}}_{ab}}{15}}, 0.5, 2.0\right)\exp\!\left(-\frac{\mathrm{JS}(p_a, p_b)}{\tau_{\text{JS}}}\right)\mathbf{1}[c_a \neq c_b]
```

with $`\beta = 0.85`$, $`\tau_{\text{JS}} = 0.22`$, and Jensen–Shannon divergence $`\mathrm{JS}(p_a, p_b)`$ preserving sharp district boundaries while denoising tiny lots.

**Multi-zone splitting (`pattern/split.py`)**: at publish time, non-public pattern-era parcels `>= 12,000 sq ft` whose `8 ft/px` `class_grid` contains `>= 2` classes each meeting `share >= 15%`, `area >= 2,500 sq ft`, and `mean_conf >= 0.70` are geometrically split along the raster class boundary before dissolving into districts.

---

## 10. Phase 8: Cliff-Free Bayesian Assembly & Temporal Consistency

Files: `src/sfzmaps/zonereader/{assemble,temporal,labels,reviews}.py`.

### 10.1 Line-Map Bayesian Hierarchical Clustering (`assemble.py`)

**1. Per-print evidence**: every kept print (`p_not < 0.50`) builds a smoothed likelihood $`P`$ over $`K`$ era codes from its calibrated top-3 readings. Placement mass $`\pi \in (0, 1]`$ is placed on: (a) each active leader arrow target lot (`p_leader >= 0.50`, leaving `max(1 - max_p, own_hit_p)` on the label's own lot), (b) a 50/50 split across the street (`<= 75 ft`) for non-arrow street-printed codes, or (c) `1.0` on the parcel interior. Per-print NLL is:

```math
\mathrm{NLL}_l(c; \pi) = -\log\!\left(\pi\,P_l(c) + \frac{1 - \pi}{K}\right)
```

**2. Priority-queue average-linkage merging**: starting strictly from individual mapped parcels (no single-linkage pre-merge, eliminating split-parcel wormholes), every adjacent region pair $`(u, v)`$ maintains the sum and count of `WallMapNet` border log-odds $`(\sum \ell_{ab}, \mathrm{cnt})`$ and accumulated label NLL vectors $`(L_u, L_v)`$. Regions merge in min-heap order while $`\mathrm{score}(u, v) < -1.0`$ (effective wall probability $`p < \sigma(-1) \approx 0.269`$):

```math
\mathrm{score}(u, v) = \frac{\sum \ell_{ab}}{\mathrm{cnt}} + w_{\text{BF}}\cdot\frac{\max\!\bigl(0,\;\mathrm{BF}_{\text{diff/same}}(u, v)\bigr)}{\sqrt{\mathrm{cnt}}}, \qquad w_{\text{BF}} = 1.0
```

where $`\sqrt{\mathrm{cnt}}`$ reflects sublinear effective degrees of freedom along spatially correlated parcel borders and $`\mathrm{BF}_{\text{diff/same}}(u, v)`$ is the exact **Heller–Ghahramani log Bayes factor** comparing two independent districts ($`H_{\text{diff}}`$) against one shared district ($`H_{\text{same}}`$) under uniform prior $`1/K`$:

```math
\mathrm{BF}_{\text{diff/same}}(u, v) = \log\frac{P(D_u, D_v \mid H_{\text{diff}})}{P(D_u, D_v \mid H_{\text{same}})} = \mathrm{logsumexp}(-L_u) + \mathrm{logsumexp}(-L_v) - \mathrm{logsumexp}\!\bigl(-(L_u + L_v)\bigr) - \log K
```

**3. Per-print NLL deduplication (`reg_multi_L`)**: whenever two regions holding halves of the same street-split or multi-arrow print merge, their separate $`\mathrm{NLL}_l(\pi_u) + \mathrm{NLL}_l(\pi_v)`$ terms are replaced by one capped term $`\mathrm{NLL}_l(\min(1.0, \pi_u + \pi_v))`$ (and votes are likewise capped at $`1.0\cdot v_l`$), preventing double-counting.

**4. Abstention (`UNKNOWN`) & 4-quarter join**: unmapped lots (`sheets == 0`) are excluded from edges and output `UNKNOWN` (`posterior = 0.0`) so missing sheets never bleed. A merged region assigns `argmax(v)` with posterior $`v_{\max}/(\sum v + 0.25)`$ only if $`\max(v_{\max}, \text{peak}_{\max}) \ge 0.35`$; otherwise it abstains as `UNKNOWN` ("Not read yet"). Each parcel in the final city output comes strictly from the quarter run that held it out.

**5. Ranked review queue**: top `300` connected districts (line maps) or assessor blocks (pattern maps) ranked by size-weighted uncertainty/conflict risk are written to `review_queue.json` and self-contained `review_queue.html` with embedded ink crops.

### 10.2 Uncertainty-Gated Temporal Consistency (`temporal.py`)
Operates strictly within 3 disjoint chronological chains (`PATTERN_SERIES`, `LINE_ZONING_SERIES`, `HEIGHT_SERIES`), never crossing families and never overriding confident single-year readings:

**Line walls (`map_neighbour_walls` + `blend_walls`, `unc_thresh = 2.0`, `alpha = 0.25`)**: aligns heterogeneous per-era sub-parcel graphs by matching unsplit parent pairs directly and split/interior edges via stepped (`±2 px`) representative border pixels, then blends a border's log-odds with the mean of finite adjacent-era neighbors **only** when $`\ell_{\text{self}}`$ is finite and $`|\ell_{\text{self}}| < 2.0`$:

```math
\ell_{\text{out}} = (1 - 0.25)\,\ell_{\text{self}} + 0.25\,\overline{\ell}_{\text{nbr}}
```

**Pattern posteriors (`blend_pattern_posteriors`, `unc_thresh = 0.55`, `nbr_conf = 0.90`, `alpha = 0.40`)**: updates a parcel via log-linear pooling $`p_{\text{out}}(c) \propto p_{\text{self}}(c)^{0.60} p_{\text{best}}(c)^{0.40}`$ **only** when $`\max p_{\text{self}} < 0.55`$ and the strongest adjacent era has $`\max p_{\text{best}} \ge 0.90`$.

---

## 11. Phase 9: Publication, Tiling & Web Archive

- **`zonereader-publish-<S>`** (`districts/solved.py`, `districts/lots.py`, `districts/assemble.py`): reconstructs era-appropriate parcel geometry (`load_parcels(year + 0.5)` using DataSF `date_map_drop`/`date_rec_drop`), projects solved sub-parcel codes onto DataSF parcels by area-weighted majority overlap, joins the period's height solve, masks pre-1969 Port piers, applies committed `inputs/<S>/overrides.csv` and `inputs/parks.csv` + `inputs/park_maps.csv`, emits exact split historic sub-polygons (`historic_parcels.fgb`, from `WallMapNet` sub-parcels on `1960`–`2000` and `PatternNet` splitting on `1921`–`1948`), dissolves `historic_parcels.fgb` into exact historic boundaries (`districts.fgb`, feeding GeoJSON/GPKG/Shapefile downloads), writes `parcels.fgb` following DataSF's exact convention (1 unique row per `blklot`, joining split-lot codes with `|` largest share first, e.g. `C-2|R-4`), and writes `stats.json` (parcel counts on `parcels.fgb`, exact land `area_sqft` on `historic_parcels.fgb` deduplicating stacked condo footprints) and `unknown_codes.json`.
- **`today`** (`districts/today.py`): intersects active DataSF parcels with current zoning (`3i4a-hu95`), emitting split `historic_parcels.fgb` → `districts.fgb` and pipe-joined split codes in `parcels.fgb` using the same two-layer DataSF convention.
- **`publish-<S>`** (`stitch.py`, `tiles.py`, all 22 series): orders warped sheets by review status and holdout error, clips overlaps via `gdalwarp -cutline` (keeping `25 ft` overlap + `70 px` plain-paper backing in paper mode), and builds `EPSG:3857` WEBP PMTiles (`quality = 85`, `z11–18`), `manifest.json`, `review.html`, and `changes.wgs84.geojson`.
- **`shared`** (`districts/shared.py`): merges all 14 zoning eras' `historic_parcels.fgb` + `today`, overlays parcels split in any era into atomic cross-era footprints (absorbing `< 250 sq ft` scan-jitter slivers so `z16` coverage stays `>= 99.99%`), collapses stacked condo footprints, extracts `0.1 ft`-snapped district edges bitmask-grouped by drawing era, and writes content-hashed `districts-<hash>.pmtiles` (`z11–16`), `districts-<hash>.table.gz`, `districts-<hash>.cards.json.gz`, and `districts.json`. In the web map (`site/components/StoryMap.tsx`), clicking a multi-piece `blklot` outlines the full `blklot` perimeter (stripping shared interior seams) whenever all halves share one code in the viewed year, and outlines only the clicked half when split.
- **Site upload (`site/scripts/publish-tiles.mjs`)**: refuses to run unless DVC confirms `data/` matches committed `pipeline/dvc.lock`, uploads only new content-hashed blobs to Vercel Blob (never overwriting existing `.pmtiles` in place), and updates `site/lib/published.json`.

---

## 12. Modeling Assumptions, Safeguards & Known Limitations

### Explicit Assumptions & Known Limitations
1. **Modern / April-2000 parcel geometry vs. historic lot splits**: Base zone-reader geometry starts from the `153,292`-lot April 2000 parcel grid (DataSF retirement timestamps only extend back to the late 1980s). Both fill-pattern maps (`pattern/split.py` on `1921`–`1948`) and line maps (`sublots.py` on `1960`–`2000`) geometrically split parcels crossed by historic zoning boundaries, emitting exact historic polygons into `districts.fgb` / `historic_parcels.fgb` and overlaying them across eras in `shared` (Issue #101). On line maps, the 4-fold learned `SplitCalibrator` resolves interior splits down to the `2×2 px` (`64 sq ft`) grid resolution floor while rejecting warp-offset perimeter skins.
2. **Cross-era wall transfer**: `WallMapNet` and its 26 logistic calibration weights train exclusively on `2000-digital-zoning` (the only series with GIS parcel ground truth) and transfer to all 13 other line zoning & height series, relying on `InkNet` normalization plus stroke-thinning and gap-swap augmentations.
3. **Pure-synthetic `InkNet`**: zero real scan pixels enter `InkNet` training, guaranteeing zero data leakage across eras/folds at the cost of a small synthetic-to-real gap mitigated by feeding raw ink alongside `InkNet` channels plus channel-dropout augmentations in downstream networks.
4. **Geographically localized `U` class (`1921`–`1948`)**: Unrestricted (`U`) occurs only in SE San Francisco; when `PatternNet` holds out the SE quarter, it retains `n - 1` SE `U` tiles in training and holds out `1` so the SE fold can still recognize checkerboard `U` hatching.
5. **Historic faithfulness in warping**: the 3-block TPS spacing, biharmonic bending penalty (`lam_bend = 2.0`), and redescending Tukey biweight assume genuine historic street realignments are sparse relative to the surrounding street grid, allowing moved streets to drop to zero weight rather than distorting the scan.
6. **Residual decision cutoffs**: while wall scoring, rotation fusion, global affine selection, BHC region merging, and temporal blending are continuous/probabilistic, discrete decision boundaries remain at `NON_CODE_CUTOFF = 0.50`, `LEADER_PROB_MIN = 0.50`, `DEFAULT_MERGE_CUTOFF = -1.0`, `DEFAULT_MIN_REGION_VOTE = 0.35`, and temporal uncertainty gates (`|lo| < 2.0`, `max p < 0.55`).
7. **Missing 13th sheet in `1990-1996-zoning`**: the archive scan set for `1990-1996-zoning` contains 12 of the 13 city sheets, leaving `10,918` parcels (`7.1%`) legitimately `UNKNOWN` rather than falsely extrapolated.
8. **Topology metadata**: `inputs/sheet_neighbours.csv` and `inputs/page_kinds.csv` (`way_up`, `map_type`, `maps` count) are committed human-verified metadata; no scan is assumed upside down (`180°`).

### Leakage & Reproducibility Safeguards
- **Strict spatial holdout**: every benchmark metric below is strictly out-of-fold (`4-quarter` for `WallMapNet`/`PatternNet`/`assemble`, `16-leaf K-D tree` for `ZoneSpotter`/`ArrowNet`/`GlyphBank`, `122 px` world-projected halo around `choose`/`test` crops for `FindNet`).
- **Pinned toolchain & content hashing**: `pixi.lock` pins GDAL/poppler/Node, `uv.lock` pins Python/PyTorch, every learned model trains locally from scratch, and `pipeline/dvc.lock` hashes every input, code import closure, and output of all 208 stages.

---

## 13. Clean-Room Full-Build Benchmarks

All numbers below come from a complete scratch run of `sfzmaps build` in an empty clone with zero local caches, pre-trained weights, or secrets:

| Series | Benchmark | Result |
|---|---|---|
| **`2000-digital-zoning`** | April 2000 zoning table (`152,489` single-zone + `354` `'/'` split lots) | **93.37%** official canonical accuracy (`10,117` wrong lots, `1,397` incidents, `15` ≥ 100 lots; `96.1%` district lines drawn, `94.8%` drawn are table lines, `90.8%` labels right, `2,738` `UNKNOWN`); **144/354 (`40.7%`)** split-zoned lots geo-split (`89/354` exact multi-zone set match) |
| **`1996-2000-zoning`** | Scored vs. April 2000 zoning table | **94.40%** official canonical accuracy (`8,561` wrong lots, `13` ≥ 100 lots; `3,236` `UNKNOWN`) |
| **`2000-digital-height`** | April 2000 height table (`152,814` lots) | **97.78%** exact string accuracy (`3,392` wrong lots; `98.48%` assigned precision; `1,093` `UNKNOWN`) |
| **`1996-2000-height`** | Scored vs. April 2000 height table | **97.67%** exact string accuracy (`3,560` wrong lots; `98.34%` assigned precision; `1,035` `UNKNOWN`) |
| **`1960`** | Hand-checked spot-check (`296` lots) | **97.6%** overall (`7` wrong): **98.6%** random (`73/74`), **97.3%** hard disagree (`216/222`, weighted `99.5%`) |
| **`1921`** | Hand-checked spot-check (`PatternNet`) | **96.7%** random (`232/240`), **93.1%** disagree (`149/160`), **91.7%** likely (`177/193`) |
| **`1964`–`1980` zoning** | `"Not read yet"` (`UNKNOWN`) lots | `1964`: `2,710` (`1.8%`) · `1968`: `2,325` (`1.5%`) · `1972`: `2,109` (`1.4%`) · `1975`: `3,020` (`2.0%`) · `1980`: `1,343` (`0.9%`) |
| **All 22 series** | Coupled crossing-TPS warp (`339/339` sheets) | **4.6–7.2 ft** world median, **3.1–10.1 ft** seam median (`1921/14` review `10.6 ft`, `1948/10` review `8.5 ft`) |
