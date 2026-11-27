#!/usr/bin/env bash
# Place the 8 sheets #76 has read, one after another (so each sheet's time is its own); logs in
# data/place/corner-spike/place__*.log.
set -uo pipefail
cd "$(dirname "$0")/../../.."
R=$PWD/data/find/trial/corner-spike/finder
for s in 1921/20180102094142210 1921/20180102094149543 1921/20180102094348509 1921/20180102100525362 \
         1960/1 1960/7 2000-digital-zoning/2000-digital-zoning-p07 2000-digital-zoning/2000-digital-zoning-p08; do
  tag=${s//\//__}
  SFZMAPS_DATA_DIR=$R SFZMAPS_MAX_USD=0 pixi run uv run --with skan==0.12.2 python \
    scripts/spikes/corner-placement-2026-11-25/place_sheet.py place "$s" > "data/place/corner-spike/place__$tag.log" 2>&1
  grep -h "'result'" "data/place/corner-spike/place__$tag.log" | cut -c1-400
done
echo "all done"
