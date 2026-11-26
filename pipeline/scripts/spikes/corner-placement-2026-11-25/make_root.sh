#!/usr/bin/env bash
# The spike's data root: today's work files up to the blocks for the 8 sheets #76 has read, then #76's blocks in
# place of the traced ones, then the frame cuts (copied, not linked).  $0.
set -euo pipefail
cd "$(dirname "$0")/../../.."
S=(--sheet 1921/20180102094142210 --sheet 1921/20180102094149543 --sheet 1921/20180102094348509
   --sheet 1921/20180102100525362 --sheet 1960/1 --sheet 1960/7
   --sheet 2000-digital-zoning/2000-digital-zoning-p07 --sheet 2000-digital-zoning/2000-digital-zoning-p08)
export SFZMAPS_MAX_USD=0
R=data/find/trial/corner-spike/finder
[ -d "$R/work" ] || uv run sfzmaps find trial root --trial corner-spike --arm finder "${S[@]}" | tail -3
# find blocks compares against the traced arm (counts only)
[ -d data/find/trial/corner-spike/traced/work ] || \
  uv run sfzmaps find trial root --trial corner-spike --arm traced "${S[@]}" | tail -3
uv run sfzmaps find blocks --run all-pieces --trial corner-spike "${S[@]}" | tail -12
R=data/find/trial/corner-spike/finder
mkdir -p "$R/frame"
for x in 1921 1960 2000-digital-zoning; do /bin/cp -cR "data/frame/$x" "$R/frame/"; done
echo "root ready: $R"
