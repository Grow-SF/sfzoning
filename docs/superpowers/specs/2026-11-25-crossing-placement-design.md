# Crossing placement: design (2026-11-25)

Branch `placement-one-process`. Supersedes `2026-11-25-corner-signal-placement-design.md`. A spike: throwaway
code under `pipeline/scripts/spikes/corner-placement-2026-11-25/`, data under `pipeline/data/place/corner-spike/`
and the spike root `pipeline/data/find/trial/corner-spike/finder/`.

## What the owner wants (his words, 2026-11-25)

- Place each sheet all at once from #76's detections, no rough placement first.
- "Stop with the first candidate with overwhelming odds."
- "Since this placement is pre-warp, the precision needs to handle that." "2000 has the least distortion, since
  it's a modern map. 1921 has the worst distortion." "Is this accounting for sub-sections of the paper's scan being
  warped differently or mis-surveyed?"
- "So really it needs to fit every street intersection to the modern map, if those streets exist, or to old/retired
  streets." "Some intersections may have more than 4 blocks. Rare, but it happens along Market."

## The method (my design; the calls are listed below)

1. **Crossings on the scan (changed 2026-11-26, owner: "you have results from #76 that SHOW WHERE STREETS ARE"; "Try
   A"; "good enough to push forward on").** Read straight off #76's street marking (`streetgraph.py`): the area #76
   calls more likely street than not, small holes (lettering) filled at a split measured per sheet from hole sizes,
   thinned to centre lines; a crossing is where 3+ centre lines meet, its arms the lines leaving it; bumps and
   nearby meeting points are judged by the street's own width there. Measured on 1921: 70% of today's crossings
   found on Section 12 (4-way 89%), 64% downtown (4-way 85%); one known flaw (several crossings merged into one
   8-armed crossing at one downtown spot) left as is. The block-corner way (`crossings.py`) is dropped.
2. **Crossings on the map.** Today's: street centre-line nodes (DataSF streets, active), with the direction of each
   street leaving the node. Retired: the same from the 798 street segments marked not active (no dates; how far
   back they reach is not known). Each crossing is labelled today or retired.
3. **Where the sheet sits** (Astrometry.net, Lang et al. 2010). Codes of 4 crossings framed by their widest pair,
   with their arms; candidates rarest first; each checked against all the sheet's crossings with an allowance that
   grows with distance from the code; the first candidate past odds of 10^9 to 1 is accepted.
4. **Every crossing.** From the accepted placement, crossings are taken outward a ring at a time. Each is predicted
   from a scale-turn-position fit to its nearest matched neighbours, so a patch of paper that bent its own way is
   followed from its edges. It is matched to a today crossing, a retired crossing, or neither, by the chance of each
   (arms included); "neither" is kept, never forced.
5. **The warp.** The matched crossings are the control points; the existing steps run on them unchanged (first warp
   image, `sfzmaps warp`, `sfzmaps place measure | warped`).

## Allowances, measured

On two sheets #76's trial placed and passed: 2000 zoning p08 (least distorted) and 1921 Section 12 `100525362`
(most). The larger of each figure is used for every sheet. These sheets are training sheets; the other 6 are held out.
Figures: a crossing's own precision (ft), drift with distance (ft per ft), arm direction precision, the share of
extra crossings. Measured against the trial's placements (made by today's corner matching): today's placement enters
only through these few numbers.

## Numbers (owner 2026-11-26: "measure and not guess")

Every number is measured from the data, set by the owner, or flagged as an engineering limit (a bound on work that
should not change answers) and listed in the report. No placeholders.

## Design calls, in plain terms (calls 1-2 are void since the change to step 1)

1. **Crossing centres from kerb corners** by looking across along the bisector. Simpler option: link corners within
   about 1.5 street widths; it fails where streets differ in width (Market against its side streets).
2. **Guesses within a third of their look-across distance are one crossing** (geometry: guesses from the corners of
   one crossing land within a few feet; the next crossing is a block away). The look-across reaches at most 3 street
   widths (an engineering limit; past it there is no facing block, e.g. the page's edge).
3. **Codes use every crossing.** No "distinctive" cut-off: rarest-first ordering puts the even grid last on its own.
4. **Arms are matched softly** (changed by the red team): an arm either pairs with one on the other side or counts
   as missed / extra at measured rates, so a crossing with an alley or ramp today's map has and the print leaves out
   still matches. Crossings need 3+ arms; 2-arm bends are left out (noise on both maps). Retired segments lying on an
   active street (268 of 798, bookkeeping) are dropped before retired crossings are made.
5. **The ring fit uses each crossing's 6 nearest matched neighbours** (engineering: enough for a scale-turn-position
   fit with spares).
6. **Real-change classification and the old pipeline's check are skipped** in the spike.

## What is reported

Per sheet: placed or not; time; crossings found, matched today / retired / neither; the street-cut score in ft (median,
90th percentile, sides measured) before and after the warp; the warped scan with today's lines on top; a picture of
the crossings by label on the warped scan. The old placement is not measured.
