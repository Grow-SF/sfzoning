# The frame as one joint decision: feasibility, measured on the training pages

2026-12-03, plan Task 1 (spec section 5). CPU only (torch float64, 4 threads), $0, nothing written under `pipeline/`.
**Verdict: not feasible as specified; the gate's stop condition holds.** The prototype join joins no pair on any page,
so lines = pieces (`n_h` up to 2,874, `n_v` up to 3,401). On the three largest pages the exact top-bottom enumeration
alone takes 55-265 s (logsumexp) and 73-212 s (max), against 17-23 s for today's `shape.decide`. Corner tables
(164-363 s), corner-notch sums (246-660 s) and the mid-side pass (up to 6.1e10 triples per page, untimed) come on top.

**Method.** Pieces come from `rules.rule_labels` (54 pages); a piece is "h" when its box is at least as wide as tall.
Pair RMS comes from each piece's ink-weighted moment sums for across = c0 + c1 s + c2 s^2 (minimum-norm least squares
where a piece is too short for a quadratic). Side pieces follow Task 2's definition, with one change: "nearer that edge"
is compared only where the labelled side runs. Over the piece's whole range, corner specks disqualified whole frame
rules (1960/7). Same pairs lie along one labelled side; other pairs are every other same-family pair. Each gets a
log-normal fit; the prior is the count share. The join is agglomerative, best pair first, while the posterior > 1/2.
`B` counts 8-connected places of ink > 0 where the dev chances' block beats map and outside (51 pages). Candidates
follow the coordinator's ruling (no quadrant); overlaps use upper-bound regions from the page edge. Timing used the 3
pages with the largest `n_h^2 n_v`. Corner tables: per-row interval sums over row prefix sums. Enumeration: every
(top, bottom) pair; left and right are reduced over the v lines split at the boxes, with box cells and l < r exact.
Corner-notch sums: suffix sums. Partial runs are extrapolated by work. On a synthetic page, tables and enumeration
equal brute force.

**Join statistics.** Same: 2,853 pairs, RMS p5/p50/p95 0.51/1.07/3.52 px, log-normal (-0.179, 2.630). Other:
37,127,700 pairs, 0.46/3.55/90.1 px (p25 1.38), (0.829, 3.782). The prior is 7.68e-5, and the largest log likelihood
ratio is 0.43 nats, so no posterior exceeds 1.2e-4; a degrees-of-freedom variant tops out at 4.2e-4. Two causes. A
free quadratic fits any two pieces that do not overlap along. Most pieces are fragments a few px long (median 4 px on
1935 p07), so counting every pair pushes the prior down to 1e-4.

**Per page** (lines = pieces; B "-" = no dev logits):

| page | n_h/n_v | B | corner notches per corner | mid-side triples | page | n_h/n_v | B | corner notches per corner | mid-side triples | page | n_h/n_v | B | corner notches per corner | mid-side triples |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1921 094142210 | 25/17 | 157 | 4.2e+02 | 1.7e+04 | 1948 11 | 32/71 | 3 | 2.3e+03 | 2.3e+05 | 1980 115319417-p10 | 348/434 | 0 | 1.5e+05 | 1.2e+08 |
| 1921 094149543 | 30/24 | 92 | 7.2e+02 | 3.7e+04 | 1948 12 | 267/235 | 1 | 6.3e+04 | 3.1e+07 | 1980-1990-height p04 | 17/29 | 0 | 4.9e+02 | 2.2e+04 |
| 1921 094219795 | 31/32 | 148 | 9.9e+02 | 6.1e+04 | 1948 2 | 221/241 | 2 | 5.3e+04 | 2.5e+07 | 1980-1990-su p02 | 19/11 | 0 | 2.1e+02 | 5.9e+03 |
| 1921 094308402 | 1223/1115 | 189 | 1.4e+06 | 3.2e+09 | 1948 7 | 1500/1957 | 3 | 2.9e+06 | 1.0e+10 | 1980-1990-zoning p01 | 81/61 | 9 | 4.9e+03 | 6.9e+05 |
| 1921 094325427 | 18/12 | 146 | 2.2e+02 | 6.0e+03 | 1948 8 | 2874/3401 | 5 | 9.8e+06 | 6.1e+10 | 1980-1990-zoning p05 | 228/72 | 0 | 1.6e+04 | 4.9e+06 |
| 1921 094333266 | 17/16 | 143 | 2.7e+02 | 8.4e+03 | 1948 9 | 1998/2485 | 2 | 5.0e+06 | 2.2e+10 | 1990-1996-height p04 | 26/32 | 0 | 8.3e+02 | 4.7e+04 |
| 1921 094355582 | 19/11 | 168 | 2.1e+02 | 5.9e+03 | 1960 1 | 140/73 | 10 | 1.0e+04 | 2.2e+06 | 1990-1996-su p01 | 76/31 | 6 | 2.4e+03 | 2.5e+05 |
| 1929 100804566-p05 | 146/53 | 222 | 7.7e+03 | 1.5e+06 | 1960 12 | 713/535 | 1 | 3.8e+05 | 4.8e+08 | 1990-1996-su p04 | 44/29 | 0 | 1.3e+03 | 9.1e+04 |
| 1929 100804566-p08 | 949/835 | 200 | 7.9e+05 | 1.4e+09 | 1960 3 | 789/774 | 0 | 6.1e+05 | 9.5e+08 | 1990-1996-zoning p24 | 122/89 | 0 | 1.1e+04 | 2.3e+06 |
| 1929 100804566-p10 | 919/449 | 144 | 4.1e+05 | 5.6e+08 | 1960 7 | 890/520 | 0 | 4.6e+05 | 6.5e+08 | 1996-2000-height p04 | 21/30 | 0 | 6.3e+02 | 3.1e+04 |
| 1929 100804566-p11 | 1048/568 | 128 | 6.0e+05 | 9.6e+08 | 1964 105639444-p02 | 189/167 | - | 3.2e+04 | 1.1e+07 | 1996-2000-su p06 | 32/24 | 0 | 7.7e+02 | 4.1e+04 |
| 1929 100804566-p12 | 1917/1177 | 243 | 2.3e+06 | 7.0e+09 | 1964 105639444-p06 | 1963/1038 | 0 | 2.0e+06 | 6.1e+09 | 1996-2000-zoning p28 | 100/53 | 0 | 5.3e+03 | 8.0e+05 |
| 1935 102853571-p04 | 849/557 | 185 | 4.7e+05 | 6.6e+08 | 1968 110513967-p02 | 164/148 | - | 2.4e+04 | 7.5e+06 | 2000-digital-height p04 | 24/34 | 0 | 8.2e+02 | 4.6e+04 |
| 1935 102853571-p06 | 1013/490 | 209 | 5.0e+05 | 7.5e+08 | 1968 110513967-p07 | 855/475 | 0 | 4.1e+05 | 5.4e+08 | 2000-digital-su p06 | 32/27 | 0 | 8.6e+02 | 4.9e+04 |
| 1935 102853571-p07 | 1076/548 | 146 | 5.9e+05 | 9.6e+08 | 1972 113004574-p01 | 192/156 | - | 3.0e+04 | 1.0e+07 | 2000-digital-zoning p01 | 55/45 | 111 | 2.5e+03 | 2.4e+05 |
| 1935 102853571-p08 | 2833/1689 | 209 | 4.8e+06 | 2.2e+10 | 1972 113004574-p08 | 456/349 | 0 | 1.6e+05 | 1.3e+08 | 2000-digital-zoning p03 | 114/60 | 0 | 6.8e+03 | 1.2e+06 |
| 1935 102853571-p11 | 69/52 | 174 | 3.6e+03 | 4.3e+05 | 1975 114142444-p02 | 163/144 | 0 | 2.3e+04 | 7.2e+06 | 2000-digital-zoning p05 | 236/99 | 0 | 2.3e+04 | 7.8e+06 |
| 1935 102853571-p13 | 1023/590 | 205 | 6.0e+05 | 9.7e+08 | 1975 114142444-p10 | 58/62 | 0 | 3.6e+03 | 4.2e+05 | 2000-digital-zoning p09 | 10/14 | 0 | 1.4e+02 | 3.1e+03 |

Max / median: n_h 2,874 / 164; n_v 3,401 / 94 (joined = unjoined); B 243 / 2; corner notches per corner 9.8e6 /
2.0e4; mid-side triples 6.1e10 / 6.0e6. For scale, pieces at least `rules.RUN` long: max 714 h / 190 v.
Overlaps (max / median, 51 pages with B): every place overlaps some corner-notch or arc region. Place x corner notch
1.0e9 / 3.5e4 pairs; place x mid-side 2.9e11 / 2.3e5. Places sharing one rectangle option (often the frame) 26,491 / 0;
starting ellipses 112 / 0; rectangle vs ellipse 49,290 / 0. Corner vs mid-side notch 8.0e17 / 1.6e11. A corner notch
always overlaps the non-zero arcs of its corner, so they are alternatives within the corner factor.

**Timings** (s, extrapolated by work; `rule_labels` 2.7-3.6 s is common to both):

| page | n_h / n_v | B (cells side) | corner tables | enum. logsumexp | enum. max | corner-notch sums (4) | today's `shape.decide` |
|---|---|---|---|---|---|---|---|
| 1948/8 | 2,874 / 3,401 | 5 (11) | 363 | 156 | 212 | 660 | 20.4 |
| 1935 p08 | 2,833 / 1,689 | 209 (130) | 164 | 265 | 212 | 337 | 22.9 |
| 1948/9 | 1,998 / 2,485 | 2 (5) | 236 | 55 | 73 | 246 | 16.9 |

Each pair costs 27-66 us, so a page comes in under today's time only with at most a few hundred lines per family.

**Float bound, indicative only.** Ink term alone (ink x (p0 - p1 - p2), weight 1 or 0.1), compared with the best cut
on the long pieces. Side lines kept (top/bottom/left/right): 1948/8 9/11/13/21, 1935 p08 9/57/29/39, 1948/9
110/2/14/82, a cut of about 100-fold. Notches barely prune under this crude bound (other sides at the page edges):
corner 2.0e7/1.0e7/1.2e7 kept, mid-side at most 1.0e11/3.7e10/3.8e10. It fails if the learned ink weight is < ~1e-3.

**Concerns.**
1. The specified join cannot join. A likely fix: a "one line" likelihood that also scores bow and tilt against their
   measured spreads (spec section 1 does not cover this).
2. Fragment fits wander (median band 1.5-2.5k px) and inflate the corner tables; Task 4 needs a short-piece geometry.
3. Many places share one rectangle, so spec section 2's "removed independently" fails. Lines crossing inside a box,
   the one open exactness case, will be common.
