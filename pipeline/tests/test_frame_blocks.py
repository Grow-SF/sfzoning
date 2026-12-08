"""Removed blocks (`blocks`)."""
import numpy as np

from sfzmaps.frame import blocks
from sfzmaps.frame.geometry import Frame, cost_field

MAP_P = np.array([0.95, 0.04, 0.01], np.float32)
BLOCK_P = np.array([0.08, 0.02, 0.90], np.float32)


def test_a_block_is_removed_and_a_map_shaped_false_one_is_not():
    # map ink everywhere; an L of it called "removed block" and, elsewhere, a solid rectangle of the same area called
    # so too. The L's own px gain more than lambda_block, but no rectangle or ellipse takes it without the map in its
    # crook, so it stays; the rectangle goes.
    h, w = 700, 900
    rng = np.random.default_rng(0)
    lum = (1.0 - (rng.random((h, w)) < 0.2)).astype(np.float32)
    p = np.broadcast_to(MAP_P[:, None, None], (3, h, w)).copy()
    L = np.zeros((h, w), bool)
    L[100:300, 100:120] = True
    L[280:300, 100:300] = True
    R = np.zeros((h, w), bool)
    R[450:470, 450:830] = True
    for m in (L, R):
        lum[m] = 1.0 - (rng.random(int(m.sum())) < 0.2)
        p[:, m] = BLOCK_P[:, None]
    D = cost_field(p, lum)
    lam = 1.5 * -D[100:300, 100:120].sum()  # between one arm's gain and the whole L's
    bounds = blocks.BlockBounds(rect_max=(600.0, 100.0), ellipse_max=(300.0, 300.0))
    kept = np.ones((h, w), bool)
    removed, _ = blocks.accept(blocks.candidates(p, D, kept, Frame(), bounds), D, kept, lam)
    assert not (removed & L).any()
    assert (removed & R).sum() >= 0.95 * R.sum()
