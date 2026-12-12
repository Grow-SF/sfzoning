"""Sheet raster warping and block-target helpers used by placement and finder trials.

Modules:
  apply     apply a per-sheet `Correction` displacement grid and write warped GeoTIFFs + footprints
  sheet     one placed sheet: its work files, scan, placement, year's lots and measured crop
  targets   block-side points and distance-to-printed-ink evaluation (used by `find.trial`)
"""
