"""The warped-scan picture (issue #69): the scan resampled onto today's map by a placement."""
import numpy as np

from sfzmaps.place import look
from sfzmaps.place.start import Similarity


def _dot_page(h=120, w=200, at=(60, 40)):
    page = np.full((h, w), 255, np.uint8)
    page[at[1] - 2:at[1] + 3, at[0] - 2:at[0] + 3] = 0
    return page


def test_a_dot_lands_where_the_placement_puts_it():
    p = Similarity(scale_ft_per_px=4.0, rotation_rad=np.radians(12.0), shift_ft=np.array([6_000_000.0, 2_100_000.0]))
    page = _dot_page()
    warped, x0, y1 = look.warp_onto_map(page, p, 4.0)
    wx, wy = np.asarray(p.to_world(np.array([[60.0, 40.0]])))[0]
    col, row = int(round((wx - x0) / 4.0)), int(round((y1 - wy) / 4.0))
    assert warped[row, col] < 64                                   # the dot is where the placement says
    dark = np.argwhere(warped < 128)
    assert np.abs(dark - [row, col]).max() <= 4                    # and nowhere else
    assert warped[0, 0] == 255                                     # outside the turned page: blank paper


def test_the_picture_is_north_up_at_the_asked_scale():
    p = Similarity(scale_ft_per_px=4.0, rotation_rad=0.0, shift_ft=np.array([6_000_000.0, 2_100_000.0]))
    page = _dot_page()
    same, _, _ = look.warp_onto_map(page, p, 4.0)
    half, _, _ = look.warp_onto_map(page, p, 8.0)
    assert abs(same.shape[0] - 120) <= 1 and abs(same.shape[1] - 200) <= 1
    assert abs(half.shape[0] - 60) <= 1 and abs(half.shape[1] - 100) <= 1
    north = np.asarray(p.to_world(np.array([[60.0, 0.0], [60.0, 119.0]])))
    assert north[0, 1] > north[1, 1]                               # the page's top is north under this placement
    assert np.argwhere(same < 128)[:, 0].mean() < 60               # so the dot (row 40) stays in the upper half
