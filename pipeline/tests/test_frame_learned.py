"""The learned chances: how often ink really is frame or box given the network's reading, fitted on the training
sheets' dev chances and applied to a page's."""
import numpy as np
import pytest

from sfzmaps.frame import learned


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(x):
    return np.log(x / (1 - x))


def test_fit_recovers_a_known_ink_curve():
    rng = np.random.default_rng(1)
    i0, i1 = 0.16, 1.3
    ink = rng.uniform(1e3, 1e5, learned.INK_BINS)
    mean = (np.arange(learned.INK_BINS) + rng.uniform(0.2, 0.8, learned.INK_BINS)) / learned.INK_BINS
    bins = np.stack([ink, ink * mean, ink * _sig(i0 + i1 * _logit(mean))], 1)
    bins[40] = 0.0                                                             # an empty bin is dropped
    assert learned.fit(bins).ink == pytest.approx((i0, i1), rel=0.05)


def test_rows_of_a_page():
    # ink read 0.625 (labelled box) and 0.004 (map); blank paper adds nothing
    lum = np.ones((10, 10), np.float32)
    lum[2, 2:6] = 0.0
    lum[7, 1:3] = 0.5
    p = np.zeros((3, 10, 10), np.float32)
    p[0], p[1] = 0.996, 0.004
    p[:, 2, 2:6] = np.array([0.375, 0.125, 0.5])[:, None]
    cls = np.zeros((10, 10), np.uint8)
    cls[2, 2:6] = 2
    rows = learned.ink_rows(p, lum, cls)
    hi, lo = int(0.625 * learned.INK_BINS), int(0.004 * learned.INK_BINS)
    assert rows[hi] == pytest.approx([4.0, 4 * 0.625, 4.0])
    assert rows[lo] == pytest.approx([1.0, 0.004, 0.0], abs=1e-6)
    assert rows.sum(axis=0)[0] == pytest.approx(5.0)


def test_apply_keeps_the_networks_split_between_outside_and_box_and_its_input():
    p = np.zeros((3, 2, 2), np.float32)
    p[:, 0, 0] = (0.4, 0.15, 0.45)
    p[:, 1, 1] = (0.9, 0.1, 0.0)
    keep = p.copy()
    ch = learned.Chances(ink=(0.7, 1.1))
    got = learned.apply(p, ch)
    c = _sig(0.7 + 1.1 * _logit(0.6))
    assert got[:, 0, 0] == pytest.approx([1 - c, c * 0.25, c * 0.75], rel=1e-5)
    assert got[2, 1, 1] == 0.0
    np.testing.assert_array_equal(p, keep)


def test_chances_round_trip_through_json():
    ch = learned.Chances(ink=(0.16, 1.0))
    assert learned.Chances.from_json(ch.to_json()) == ch
