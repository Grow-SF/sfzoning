"""Map-frame finder (issue #71): which px of each scanned page are map, frame, or a block to remove.

`layout`: a frozen DINOv2 backbone with small heads gives three chances per px: map, outside the frame (rules, corner
boxes) and removed block (legends, title blocks, compass roses, "SECTION N" badges inside the frame).
`shape`: the frame cut, a rectangle fitted to the network's border (`border`), sides snapped to printed rules or the
page edge (`snap`), corners square, box or fillet (`corners`), the year's shared frame (`year`), every number measured
on the training frames (`measure`, `spreads`); removed blocks inside it (`blocks`); printed rules read on the learned
chances (`learned`). `decide`: the per-pixel cut, for pages of several maps. `run`: model fit, dev and test scores,
every page; `scores`, `calibrate`, `look`: scoring and pictures.
Design: docs/superpowers/specs/2026-12-03-frame-from-network-border-design.md.

Everywhere in this package:
- $0: no paid reads, no LLM output as input.
- Inputs: page.png (as scanned), inputs/frame-labels/ and inputs/page_kinds.csv only; never old crops or placements.
- One process for every series: no per-series or per-year branch or threshold; no series or scale input to the heads.
- Deterministic: seeded, same bits on rerun.
- On mps, run inside sfzmaps.gpu.gpu_turn; at most 4 threads per job.
"""
