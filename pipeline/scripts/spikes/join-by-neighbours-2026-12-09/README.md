# Join a year's sheets by their neighbours (trial, December 2026)

A trial, not part of `sfzmaps build`. It joins the scanned zoning-map sheets of one year to each other, print to
print, before anything is placed on the street map.

## Why

The placement on this branch starts every sheet from a hand-drawn latitude/longitude box and then fits each sheet on
its own. The owner rejected that: a sheet's place depends on its neighbours' places, and the sheets themselves say
which sheet lies on which side. The process he asked for:

1. frame cut (`sfzmaps frame`), street finder (`streets-<S>` stages): as they are;
2. **join** a year's sheets to each other from a hand table of neighbours (this trial);
3. place the joined year once on the street map, today's streets plus the retired ones (not started);
4. one warp in which the sheets stay separate sheets that move together (not started; today's `whole.fit_whole`
   warps one merged picture);
5. publish.

## Run it

    cd pipeline
    uv run python scripts/spikes/join-by-neighbours-2026-12-09/run_nosweep.py run series=1968
    uv run python scripts/spikes/join-by-neighbours-2026-12-09/run_nosweep.py run series=1980 evidence=edge

About 30 seconds and 2 GB a year, CPU only, no paid calls. It needs the year's frame cuts and street finder outputs
(`data/frame`, `data/streets/<S>/<sheet>.npz`; stages `frame` and `streets-<S>`), and reads
`inputs/sheet_neighbours.csv` (series, sheet, side, neighbour: read by eye from each sheet's "SEE SHEET n" or
"Join Sec. n" notes; 1980 from sheet 1's index; 1948's sheets state only 8|9 and 9|11).

It writes `data/place/join-trial/<S>/final/`: `seams-<S>.jpg` (each sheet's extracted streets, neighbours in two
colours, white where they coincide), `mosaic-<S>.jpg` (the scans), `run.log`'s content on stdout, and
`pairs-`, `mixture-`, `loops-`, `sheets-<S>.csv`.

## What it does

Files: `run_nosweep.py` (entry), `join.py` (Fourier steps, match map), `mixture.py` (weighted solve), `run_year.py`
(loading, street pictures, pictures), `s2_year.py` (crossing fit).

1. **Rotation and size.** Per neighbour pair, one Fourier (log-polar) comparison of the two sheets' street pictures
   (centre lines drawn at the sheet's median street width), each faded from its joining side to nothing at half the
   sheet's depth (`join.sheet_turn`). A pair whose best size lies on the border of the allowed range (5% either way)
   counts as not measured. One rotation and size per sheet by least squares over the pairs (`solve_turns`).
2. **Match map.** Per pair, a score at every shift from one FFT (`join.surface_at`): phase correlation x the share of
   street ink that lands on street ink x a breadth/depth factor (long along the joining side, shallow across it).
   The only use of the table's side is `join.half_plane`: the neighbour's centre lies beyond the sheet's centre on
   that side. With `evidence=edge` the pictures are street crossings drawn as discs: the crossings on the outer edge
   of one sheet's drawing against all of the neighbour's crossings, both ways, the two maps added (`join.surface_for`,
   `run_year.boundary_flags`).
3. **Placing.** One weighted least-squares solve of every sheet's shift; a pair that contradicts the rest is
   discounted by a two-part mixture and re-solved until the weights settle (`mixture.choose`).
4. **Crossing fit.** Street crossings of neighbours matched (mutual nearest within half the seam's shortest street
   repeat), then every sheet's shift and a small correction to rotation and size solved together, rotation and size
   held to step 1's values by the spread step 1's own measurements show (`s2_year.solve_held`).

## State, 2026-12-09

Judged by eye on the seams pictures; nothing here is checked against the published maps.

- **1960, 1964, 1968, 1972, 1975** (sheets overlap by about four avenues): joined; most seams within a few scan
  pixels. Loose seams remain (1968: 5|6, 5|13, 6|12; 1972: 11|12, 6|12). One or two pairs a year are thrown out by
  step 3 and placed from the others. These runs are on the frame cuts before PR #84; their `streets-<S>` stages are
  stale.
- **1980**: not right. No block is printed on two sheets: each drawing stops at a street 75 to 650 scan px inside its
  printed frame, and the neighbour starts at that same street (Fell St between sheets 2 and 7, Ulloa St between 5
  and 13). With the default evidence the right place scores zero. With `evidence=edge` on the PR #84 cuts most
  sheets meet at their boundary street, and three faults remain:
  - sheet 12 lies far south of its place: all three of its pairs (6|12, 11|12, 12|13) hit the size border in step 1,
    so it has no rotation or size measurement;
  - sheet 5 (and 13 with it) lies about two blocks north along its straight boundary street with sheet 6; the 4|5
    pair disagreed by that much and was thrown out;
  - sheets 9 and 10 lie on top of each other (not looked into).
- **1921, 1929, 1935**: jumbled, not looked into. Step 1 returns impossible values on some pairs (90 and -49 degrees
  in 1921) and many sizes on the border.
- **1948**: only sheets 8, 9, 11 are in the table.

Known and not used: a neighbour's frame must lie along the sheet's stated side (only the loose half-plane is used);
every scan is north up by its way-up, so rotations beyond a few degrees cannot be real; the sheets of one year are
printed at one scale.

## The owner's rules for this work

- No loop over candidate values of any parameter (angles, sizes, depths, shifts, candidates tried one by one). Only
  all-at-once forms: one FFT over every shift, running sums.
- No hand-picked numbers. Still typed here: `STREET_PX = 3`, the 5% size range (`SIZE_SPAN`), `D_THETA`, `D_RHO`,
  `LOW_CELLS = 4`, `MIN_MATCHES = 3`, the round-off floors. `FADE = 0.5` is the owner's.
- One change at a time, run on real years, the whole-map picture shown each time. A result he called good is not a
  reference to measure later runs against.
- Tried and dropped, with the reason: frame tilt as the rotation (drawings sit turned 2 to 6 degrees inside their
  frames); an affine fit per sheet (absorbed matching errors); thin one-pixel centre lines (ties); a
  whole-maps-together step after the solve (made 1968 and 1972 worse); rotation and size frozen exactly (left seams
  20 to 40 px apart).
