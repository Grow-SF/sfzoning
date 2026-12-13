# Seam pairing by likelihood: design (2026-11-30)

Plan: `docs/superpowers/plans/2026-11-30-seam-pairing.md` (removed from the tree in 33663674; in git history at its
parent). Evidence: the pairing tests run while it was built.

## In plain words
Where two sheets overlap, the placement pairs the street crossings both sheets printed and fits the sheets to each other
through those pairs. Today a crossing is only considered when the two rough placements put its two copies within a fixed
distance (four "broad" spreads, about 70 ft). Three 1921 seams have rough placements about 85 ft apart, so they lost
their pairs and the same blocks print twice there. The fixed distance goes. For each seam the program works out how far
one sheet sits from the other, with any small turn or scale, using every crossing in the overlap at once. Then it pairs
each crossing with its most likely partner. You will see the first placement made again, beside the approved one: the
overview, Glen Park, Market Street, downtown, Bayview and Lake Merced.

## The model: one seam, sheets A and B, from A's side
- `a_i`, `b_j`: each sheet's crossings inside the overlap of the two rough footprints, in ft under the rough starts
  (`n_A`, `n_B`). `c` is the mean of the `a_i`, and `r_i = |a_i - c|`.
- `T`: the seam's similarity (scale `s`, turn `θ`, shift). It carries an A crossing to where B prints it. The seam's
  offset is `d = T(c) - c`.
- Two copies of one crossing differ by N(0, v·I). Each copy is drawn well (core `κ`) or badly (broad `β`, share `q`), each
  independently, using the allowance table's cell at `r_i` (`Allowances.cvec`, measured on the 2000 training sheet). So `v`
  is one of {2κ², κ²+β², 2β²}, with weights {(1-q)², 2q(1-q), q²}. `f_i` is the density of that mixture.
- `ρ_B = n_B / overlap area`, B's crossings per sq ft, taken from the page. `π` is the share of A's crossings that have a
  partner in B; it is fitted.
- **L(T, π) = Π_i [ π Σ_j f_i(b_j - T(a_i)) + (1 - π) ρ_B ]**. It is a product over A's crossings, so evidence adds up.

Fitting it:
1. **Search.** `T` is a shift only, on a lattice of step `h = σ_min/2`. `σ_min` is the narrowest pair spread, √2 × the
   smallest core at the overlap's `r_i`. The lattice covers the disc of radius one block around zero, where one block is
   the smaller of the two sheets' median nearest-neighbour crossing distance. At each node, `π` is the exact maximiser
   (the score in `π` is monotone, so bisection finds it).
2. **Refine.** Start from the lattice's local maxima, highest first, and alternate three steps: `π` exactly given `T`;
   each pair's and each component's responsibility; `T` by the weighted similarity (`fingerprint.similarity`, with weight
   Σ_c resp/v). The fit stops when log L changes by less than 1e-10 of itself. If it reaches `MAX_ROUNDS` it refuses,
   naming the seam.
3. **Rival.** The first refined maximum whose offset lies more than `σ_min` from the first one is its rival. Lattice
   maxima within `σ_min` of the first count as the same maximum. Of the two, the higher is the seam's fit. **margin** =
   log L(fit) - log L(rival), in nats, where the margin's rival is refitted at shift (and π) only, with the fit's own
   turn and scale held, from the next lattice maximum more than `σ_min` from the fit's offset; it is null when the disc
   holds no other maximum. No threshold acts on it.

B's side is the same function with the roles swapped and `ρ_A`. Turn and scale sit inside the model (controller's call:
seam `...254223|...525362` is not a single shift).

## Ties (decision 2, controller's call: no window may cut true pairs)
Under its side's fit, each crossing has one explanation per possible partner b_j, `π f_i(b_j - T(a_i))`, and one for no
partner, `(1-π) ρ_B`. Its most probable explanation wins. **A tie is (i, j) where a_i's explanation is b_j under A's
fit and b_j's explanation is a_i under B's fit.** There is no probability cut.

Each tie's `disc_ft` feeds the joint stitch's chance term, π·disc². It becomes the smaller of the radius inside which
that partner could have won under either side's fit (solve `π f_i(r) = (1-π) ρ_B` for r, which has one answer because
`f_i` falls with r; infinite on a side whose π is 1) and the other sheet's crossing-spacing radius in the overlap,
√(area / (π max(n_A, n_B))). This replaces
`DISC_BROADS × broad`, and `pairs.DISC_BROADS` and `pairs.shared_crossings` are removed. `stitch.py` is unchanged apart
from a docstring.

**No ties, recorded and logged** (decision 4). This happens when either side has fewer than `MIN_CROSSINGS = 3`
crossings in the overlap: two pairs fix a similarity exactly and leave nothing to check it (designer's call; it covers
`...219795|...355582`, with 4 and 2 crossings). It also happens when either side's highest lattice node lies within one
step of the disc's edge, or its refined fit's offset does, because then the offset is not determined within the search. A sheet left with no tie keeps its
rough start, as today.

## The record (decision 6, controller's call: a weak seam must be visible)
`pairs.json` gains `"seams"`, one per overlap, sorted by (a, b): `a, b, status, crossings_a, crossings_b,
search_radius_ft, ties` (count), `spacing_ft, disc_set_by`, and `from_a` / `from_b` (`offset_ft, turn_deg, scale, pi, loglik, margin_nats,
rival_offset_ft, rounds`, or null). Strict JSON, sorted keys, no times or paths. `place_series` keeps its shape.

## Not built, and what remains
- **No prior on the offset** (decision 1, controller's call). It changed nothing on 1921. Its sample rests on choices
  nobody measured: 11 of the 13 2000 sheets have no districts, and "edge" was defined ad hoc. At half scale it broke a
  seam. It is parked for the first series where a rival offset comes close; the recorded margin shows where that happens.
- **Not built because they failed:** a kernel vote combined with a prior (evidence does not add up), and a window from
  the 2000 map at a typed coverage.
- **Remains in neighbouring code, rough start only:** `fingerprint.match` keeps its `4 × broad` candidate window (audit
  row 27), its `3√2·core` agreement cut and its `exp(-e²/4core²)` weight (rows 28-29).
- **Assumptions carried from the tested script:** each copy has the table's per-crossing spread, and the two copies
  are independent; crossings are independent given `T`; only crossings inside the rough overlap count; the search
  reaches one block (an offset beyond that on a regular grid could land a block off, and its small margin is recorded).
- **Fallback** (decision 2). If plan Task 1 does not at least match the tested chain, that chain is built instead: the
  likelihood offset (A's side), then `shared_crossings` with B carried by it, then the per-seam similarity refinement.
  Two hand-picked factors then remain: `pairs.DISC_BROADS = 4` (`# inherited:`, kept in `INHERITED`) and
  `fingerprint.candidates`' inline `4 × broad`.

**Rules, speed, acceptance** (controller's calls, from the owner's standing rules). Decision 3: all measured, nothing from
1921. Decision 4: one process for every series. Decision 5: seconds per series, which Task 1 measures. $0 throughout.
Decision 7: `sfzmaps place series 1921 --out data/place/stitch-pipeline/second`, then the existing picture commands with
label `second` (overview plus five places, approved against second). The owner judges them by eye.
