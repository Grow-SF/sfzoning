"""Paths, CRS, thresholds, model id and credit strings."""
import json
import os
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SFZMAPS_DATA_DIR") or PIPELINE_DIR / "data")
RAW_DIR = DATA_DIR / "raw"
REF_DIR = DATA_DIR / "ref"
WORK_DIR = DATA_DIR / "work"
OUT_DIR = DATA_DIR / "out"
# Hand-made inputs, in git (sfzmaps.inputs)
INPUTS_DIR = Path(os.environ.get("SFZMAPS_INPUTS_DIR") or PIPELINE_DIR / "inputs")

WORK_CRS = "EPSG:2227"
TOLERANCE_FT = 6.0  # kept at 6 after Task 13 tuning (see the tuning notes)
PASS_FRACTION = 0.95  # superseded as the pass rule (owner, 2026-10-29); TOLERANCE_FT stays for display
# Pass rule: on held-out blocks, median <= PASS_MEDIAN_FT and p95 <= PASS_P95_FT, and the
# sheet is not misplaced (sfzmaps.score). Owner, 2026-10-29: 5 / 12 ft. Relaxed by the owner on
# 2026-10-30 to 7 / 15 ft: the zoning colours now follow today's lot lines, so scan precision
# only affects how the paper scans sit, and the 36 sheets between 5 and 7 ft (at most 4 screen
# px at z18) were flagged without looking misaligned.
PASS_MEDIAN_FT = 7.0
PASS_P95_FT = 15.0
# Scale-aware pass bar (owner, 2026-10-29): corner error is roughly constant in scan pixels,
# and the 1980+ office-copier scans are coarser (~4 ft/px vs ~2.7 ft/px for 1929-75). Both
# limits are multiplied by k = max(1, ft_per_px / PASS_REF_FT_PER_PX), where ft_per_px is
# the sheet's final transform scale (median local scale; sfzmaps.score.pass_limits).
PASS_REF_FT_PER_PX = 2.7
# Misplacement detector (sfzmaps.placement / score). A sheet is misplaced when
#  * fewer than MISPLACED_MIN_INLIER_FRAC of its corners are inliers (geometry alone); or
#  * fewer than MISPLACED_MAX_LABEL_AGREEMENT of its "local" labels (within
#    MISPLACED_LOCAL_FT of their named block/street) land on it, over at least
#    MISPLACED_MIN_LABELS such labels: a shift of a few blocks; or
#  * fewer than MISPLACED_MAX_LABEL_AGREEMENT of ALL its checkable labels land on their
#    feature (at least MISPLACED_MIN_LABELS) AND fewer than MISPLACED_WEAK_INLIER_FRAC of
#    its corners are inliers. Label failure alone is not enough: renumbered blocks and
#    renamed streets (1921) fail it on correctly placed sheets (Task 13c: correctly placed
#    1921 sheets have inlier shares 0.30-0.41 at agreement 0.14-0.18; the misplaced
#    1948/10 and 1921 section 11 have 0.02-0.03).
MISPLACED_MAX_LABEL_AGREEMENT = 0.2
MISPLACED_MIN_LABELS = 20
MISPLACED_MIN_INLIER_FRAC = 0.05
MISPLACED_WEAK_INLIER_FRAC = 0.15
MISPLACED_LOCAL_FT = 1000.0
MAX_REAL_CHANGE_FRAC = 0.15  # more real change than this share of scored+real_change: review
ROUGH_TOL_FT = 150.0  # rough fit (Task 8) error budget; caps the refine translation vote
# Ridge in ft^2 on the normalized TPS (units in sfzmaps.transform) of the final sheet
# warp. Task 13 tuned it by block-held-out cross-validation on the 1948/1960 sheets: 1.0 was
# too stiff to follow real paper/drafting distortion; 0.01-0.1 predicts unseen blocks best.
# 0.1 keeps nearly all of that gain while a whole block that really moved 15 ft pulls the
# warp only ~5 ft (0.03: ~8 ft), so history is not warped away. Notes:
# docs/superpowers/notes/2026-10-29-tuning.md.
TPS_SMOOTHING = 0.1
# Stiff smoothing for coarse fits: the rough anchor fit (label anchors are only good to
# ~100 ft) and refine's widest-radius stage (divided by 10 per stage, never below
# TPS_SMOOTHING). Independent of TPS_SMOOTHING so tuning the final warp cannot loosen them.
COARSE_TPS_SMOOTHING = 1000.0
# Smoothing for sparse hand-placed control points (review/editor GCPs, the answer-key
# fallback: 8-40 points). TPS_SMOOTHING is tuned for 600-2500 dense corners and would nearly
# interpolate a sparse set (a 40 ft misclick moves a 10x10 grid 16-27 ft at 0.1, 5.5-14 ft
# at 1.0, the Task 7 value).
MANUAL_TPS_SMOOTHING = 1.0
# A reviewed GCP set (review.json / the editor) with at least this many enabled GCPs is
# dense, like the automatic warp it was usually seeded from, and is fit with TPS_SMOOTHING;
# a sparser one with MANUAL_TPS_SMOOTHING (sfzmaps.runner.smoothing_for). Re-saving an
# unchanged ~1400-GCP automatic sheet at 1.0 stiffened its warp (held-out p50 4.48 -> 5.11 ft).
REVIEW_DENSE_MIN_GCPS = 100

ROOT_FOLDER_ID = "10p74RwqmzeQFBrBqjxXdmEOUREx0BLgO"

RUMSEY_CREDIT = "David Rumsey Map Collection, David Rumsey Map Center, Stanford Libraries"

# score.json format/logic version: bump whenever pass or answer-key-fallback logic changes;
# a score.json with a missing or lower version is stale and rescored.
SCORE_VERSION = 6  # 6: pass bar 7 / 15 ft (owner, 2026-10-30); 3: Task 13c misplacement rule (label failure needs weak geometry)
                   # 4: scale-aware pass limits (PASS_REF_FT_PER_PX)
                   # 5: review held-out refits on the review's own GCPs; answer-key pixels
                   #    shifted to pixel centers (rewrites misplaced-fallback key transforms)
