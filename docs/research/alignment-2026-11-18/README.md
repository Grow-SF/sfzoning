# Sheet alignment measures, 2026-11-18

The 11-18 analysis behind issue #69.

- `report.md` (and `tables.md`, `aggregate.json`): measures M1 (disagreement between overlapping scans), M2 (bending of
  straight print) and M3 (both against distance to the nearest control point), for 1921 and two 2000 sheets.
- The scripts as they ran are on branch `worktree-issue-69` (they name the machine paths they ran from, so they are
  left out here); `pipeline/src/sfzmaps/place/measures.py` carries the measures forward.
- The per-window and per-line outputs (`m1/`, `m2/`, `logs/`, 68 MB) are in the git-ignored
  `pipeline/data/research/alignment-2026-11-18/` of the issue-69 worktree.
