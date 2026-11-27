#!/usr/bin/env bash
# Time the voting with chosen code sizes (BANDSEL), one sheet at a time (alone on the machine).
cd "$(dirname "$0")/../../.."
for sel in 2 1,2; do
  for s in 1921/20180102094149543 1921/20180102094142210 2000-digital-zoning/2000-digital-zoning-p08; do
    echo "code sizes $sel: $s"
    BANDSEL=$sel V_MAX=1000000 uv run --with skan==0.12.2 python \
      scripts/spikes/corner-placement-2026-11-25/profile_vote.py "$s" 2>&1 | grep -E "^(placed|not placed)"
  done
done
