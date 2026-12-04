"""Map-frame finder (issue #71).

A frozen pretrained backbone's features (`layout`, DINOv2 with small heads) give each page's layout as three chances
per pixel: map, outside the frame (the printed frame, corner boxes and all) and removed block (legend and title
blocks, compass roses and "SECTION N" badges, deleted wherever they sit inside the frame).  The decision (`shape`)
starts from the network's own border (`border`): one rectangle fitted to it, each side snapped onto a printed rule or
the page edge (`snap`), each corner square, a legend box or a fillet (`corners`), every number measured on the
training frames (`spreads`, `measure`); the removed blocks are rectangles or ellipses inside the cut (`blocks`); the
per-pixel cut (`decide`) is kept for pages of several maps.  `run` orchestrates the held-out run, the final
heads, the border model (measured on the training sheets' held-out chances, stored in the frame `model.json`) and
every page, and ranks the pages least certain side or corner first for the eye; `scores`, `calibrate` and `look`
score and picture it.
Design: docs/superpowers/specs/2026-11-20-frame-crop-design.md (amendment 3) and
docs/superpowers/specs/2026-12-03-frame-from-network-border-design.md (the frame decision)

Constraints that hold everywhere in this package:
- $0: no paid reads, no LLM output as input.
- Inputs are only page.png (as scanned), inputs/frame-labels/ and
  inputs/page_kinds.csv; never the old crops or placements.
- One process for every series: no per-series or per-year branch or threshold.
- No series or scale input to the layout heads.
- Deterministic: seeded, deterministic algorithms, same bits on rerun.
- On mps, run inside sfzmaps.gpu.gpu_turn; at most 4 threads per job.
"""
