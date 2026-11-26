"""SPIKE (2026-11-26): does each right placement beat its own one- and two-block shifts?  From calibrate.py's saved
scores: the first N_SHIFT_BASES right placements each made 8 shifts (2 directions x -2, -1, 1, 2 blocks), in order.

  uv run python scripts/spikes/corner-placement-2026-11-25/margins.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import allowances  # noqa: E402
import calibrate  # noqa: E402

for sid in allowances.TRAINING:
    series, sheet = sid.split("/")
    c = json.loads((allowances.OUT / f"calibration__{series}__{sheet}.json").read_text())
    for name in ("points", "points+streets"):
        R = np.array(c[name]["scores"]["right"][:calibrate.N_SHIFT_BASES])
        S = np.array(c[name]["scores"]["shift"]).reshape(calibrate.N_SHIFT_BASES, 8)
        margin = R - S.max(1)                                   # right minus its best shift
        print(f"{sid} {name}: right beats all 8 of its shifts in {int((margin > 0).sum())}/{len(margin)}; "
              f"margin quartiles {np.percentile(margin, [0, 25, 50, 75]).round(1)}")
