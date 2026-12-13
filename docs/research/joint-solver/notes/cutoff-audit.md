# Hard cutoffs in the W3 run's code (audit, 2026-11-12)

Categories: **A** modelling cutoff (should become a probability), **B** final decision (fine), **C** numerical safety
(fine), **D** measurement / report only. W3 reads the OLD merged page (the old mosaic), with odds built on
zstrokeev5_old. The audited R&D scripts were one-off scripts that were not kept, so each row names the step it was
found in.

## The A rows most likely to cause wrong zoning
1. **Solver walls.** The bubble solver: a border at odds > 0 passes no push; at <= 0 it passes at least half.
   - The bubble solver: walled areas are connected components over odds <= 0.
   - The merge-decision fit and the no-label naming: the same areas are used for training.
2. **Label pinned to one lot, with its code = its top reading** (the bubble solver).
   - Second readings never compete.
   - RULE cost keeps the code through merges.
3. **Print placement** (the label placing, print trust and street-side steps, and the bubble's real-map runner).
   - A print belongs to the single lot under its text-box centre.
   - "On a street" is yes/no.
   - It gets exactly one far-side lot.
4. **The hinge at odds 0** (the bubble's core with repw 0 in the bubble solver; the bubble solver's film features).
   - Crossing a border with odds > 0 costs nothing in the cut.
   - The film features split borders at exactly 0.
   - The same-code film rate RF is assumed, not measured.
5. **Per-sheet cleaning.** Not measured before 2026-11-12.
   - Block-line erasing: all ink on a 2000 block outline is deleted unless the heavy/thin split (w >= T) called that
     edge heavy.
   - Letter erasing: letters are erased only if on_ink >= .40 and cover >= .6; it decides "line vs letter" by fixed
     rules; further steps cover the erase and despeckle.
   - The old mosaic: a sheet's ink is used only where it is > 0.5 inside its drawn footprint.
6. **Whole-wall stage** (the bubble's core, used by the odds loop and the one-model comparison): areas are merged greedily
   while the summed odds are < 0.  Measured: on raw ink it joins areas across 98% of the SE lines raw lost; it is the
   main reason clear lines are missed (+2.9 when missed vs +4.8 when found).
7. **Single nearest stroke** (stroke evidence, enclosure and the ink measures): each border pixel sees
   only the nearest stroke or closing, so a district line behind a nearer stroke is invisible.

## Other A rows
- **Prints:**
  - Print trust and label placing: only Terra boxes tagged "zoning code".
  - Print trust: IoU > .3, top turned reading, known codes only.
  - Label placing: only kind "use".
  - Label placing: one label point per box.
  - Label placing: inside the drawn footprint only.
- **Closings:**
  - Closings: street ground and lot lines only.
  - Closings: 512 ft reach.
  - Closings: one closing per loose end.
  - Whole lines: nearest stroke within 250 ft.
  - Whole lines: greedy junction pairing.
- **Placement:**
  - Lot placing: a cut lot goes wholly to one side.
  - Case A offsets: street classes < 150 merged, counted over all quarters.
  - Case A offsets: cos bins at 1/3, 2/3.
- **Training targets and sets:**
  - Film-judgement training: truth = more than half of the film's borders.
  - No-label naming: "labelled" = any print.
- **Frame:** the R&D frame finder (search windows, 4 px runs, 70% dark legend row, 60% / 1 px fit rule).
- **Solver:**
  - The bubble solver: group trust = max.
  - The bubble solver: insulation only from films with pf > .5.
- **Low impact:**
  - enclosure levels (fitted weights), ink measures 6 ft / 12 ft (tree inputs);
  - the stroke finder's spur;
  - stroke evidence's text-box shape and placement;
  - NOSUD;
  - push calibration / no-label naming / merge-decision fit row filters.

B, C, D rows: none change the reading.

## Related measurements (2026-11-12)
- **Gaps are not gaps** (owner, looking at a picture of the gaps): they are lines drawn half to one parcel off (drafting or
  data), lines following a street instead of a right angle, curves, reclassified parcels, condo slivers, or misreads.
- **Ink kinds along the 632 mi of district line** (a mixture over distance profiles, raw page), with
  expected misses (74 mi):
  - heavy line on the border: 405 mi, 14 mi missed;
  - heavy line about 9 ft off: 104 mi, 13 mi missed;
  - heavy line 16-45 ft off with thin ink nearer: 73 mi, 31 mi missed;
  - nothing within about 370 ft: 23 mi, 15 mi missed.
- **Clear lines missed**: the whole-wall stage, and across streets the evidence looks only near the
  street's middle, so a line drawn along a street edge counts against.
