"""Synthetic street masks and allowance fixture for placement tests (`test_place_stage.py`, `test_place_streets.py`,
`test_place_reference.py`)."""
import json
import math
from pathlib import Path

import numpy as np

ARM_PX = 55  # how far each street runs past its crossing in synthetic masks
FIXTURE = Path(__file__).parent / "fixtures" / "place" / "allowance_table_p08_last_band.json"


def _band_rows(centre: int, width: int) -> slice:
    """The `width` px rows (or columns) of a street whose middle row is `centre`."""
    return slice(centre - (width - 1) // 2, centre - (width - 1) // 2 + width)


def plus_mask(size: int, centre: tuple[int, int], width: int) -> np.ndarray:
    """(size, size) bool: two streets `width` px wide crossing at `centre` (row, col)."""
    m = np.zeros((size, size), bool)
    m[_band_rows(centre[0], width), :] = True
    m[:, _band_rows(centre[1], width)] = True
    return m


def band_with_spur(width: int, spur: int) -> np.ndarray:
    """A street `width` px wide along the rows, with a stub `spur` px tall out of its top edge."""
    arm = ARM_PX
    h, w = arm + width + arm, 2 * arm + width
    m = np.zeros((h, w), bool)
    top = arm
    m[top:top + width, :] = True
    m[top - spur:top, _band_rows(w // 2, width)] = True
    return m


def jogged_crossing(width: int, jog: int) -> np.ndarray:
    """A street `width` px wide along the rows with side streets offset by `jog` px."""
    arm = ARM_PX
    h, w = arm + width + arm, 2 * arm + width + jog
    m = np.zeros((h, w), bool)
    top = arm
    m[top:top + width, :] = True
    up = arm + width // 2
    m[:top, _band_rows(up, width)] = True
    m[top + width:, _band_rows(up + jog, width)] = True
    return m


def chance_with_holes(specks: int, blocks: int, block_px: int) -> np.ndarray:
    """float32 street chance with `specks` 1-px holes and `blocks` square holes of size `block_px`."""
    h, w = 3 * block_px, (2 * max(blocks, specks) + 1) * block_px
    p = np.ones((h, w), np.float32)
    for i in range(blocks):
        c = (2 * i + 1) * block_px
        p[block_px:2 * block_px, c:c + block_px] = 0.0
    for i in range(specks):
        p[block_px // 2, (2 * i + 1) * block_px + block_px // 2] = 0.0
    return p


def angle_set_close(got, want, tol: float) -> bool:
    """True when `got` and `want` (radians) pair off one-to-one within `tol` on the circle."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    if len(got) != len(want):
        return False
    d = np.abs((got[:, None] - want[None, :] + math.pi) % (2 * math.pi) - math.pi)
    pick = d.argmin(axis=0)
    return len(set(pick.tolist())) == len(want) and bool((d[pick, np.arange(len(want))] <= tol).all())


def allowance_table() -> dict:
    """2000 p08's measured allowance table (last band) for `test_place_reference.py`."""
    return json.loads(FIXTURE.read_text())
