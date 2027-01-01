"""Map-frame finder (issue #71): which px of each scanned page are map, frame, or a block to remove.

`layout`: a single-stage pure-PyTorch U-Net (`FrameNet`, 2 final seeds) gives three chances per px: map, outside the frame
(rules, corner boxes) and removed block (legends, title blocks, compass roses, "SECTION N" badges inside the frame).
`shape`: the frame cut from the network's output: the rectangle holding the most log odds of "inside the frame"
(`sumrect`), refined on page px with the learned frame-ink curve (`learned`) so frame-border ink sits outside while
blank map paper stays kept, each corner square, rounded or a legend box on the same field (`corners`, boxes bounded by
the training labels); removed blocks inside it (`blocks`) on the learned chances. `decide`: the per-pixel cut, for
pages of several maps. `run`: model fit, dev and test scores, every page; `scores`, `calibrate`, `look`: scoring and
pictures.
Design: docs/superpowers/specs/2026-12-03-frame-year-level-design.md (its 2026-12-07 note).

Everywhere in this package:
- $0: no paid reads, no LLM output as input.
- Inputs: page.png (as scanned), inputs/frame-labels/ and inputs/page_kinds.csv only; never old crops or placements.
- One process for every series: no per-series or per-year branch or threshold; no series or scale input to the heads.
- Deterministic: seeded, same bits on rerun.
- On mps, run inside sfzmaps.gpu.gpu_turn; at most 4 threads per job.
"""
