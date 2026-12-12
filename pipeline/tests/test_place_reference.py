"""Tests for `sfzmaps.place.reference` and `sfzmaps.place.placeref` (`data/placeref/today.npz`)."""
import math

import numpy as np
import shapely

from sfzmaps.place import placeref, reference
from sfzmaps.place.placeref import City

JOIN_FT, SPLIT_FT = 1.1244038508988852, 12.393678197336598  # measured on data/ref/streets.parquet
SPACING_FT = 223.18


def _plus(arm_ft: float) -> list:
    """Four active segments from the origin, east, north, west and south."""
    return [shapely.LineString([(0.0, 0.0), (dx * arm_ft, dy * arm_ft)])
            for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1))]


def _reference(lines, active):
    active = np.asarray(active, bool)
    return reference.build_reference(lines, active, reference.inactive_medians(lines, active), JOIN_FT, SPLIT_FT)


def test_a_node_of_three_active_ends_is_todays_crossing_and_a_kept_retired_end_makes_a_retired_one():
    gone = shapely.LineString([(0.0, 0.0), (SPACING_FT / math.sqrt(2), SPACING_FT / math.sqrt(2))])
    xy, status, counts = _reference(_plus(SPACING_FT) + [gone], [True] * 4 + [False])
    assert sorted(status.tolist()) == ["retired", "today"]
    np.testing.assert_array_equal(xy, np.zeros((2, 2)))
    assert counts == {"inactive_dropped": 0, "inactive_kept": 1}
    xy, status, _ = _reference(_plus(SPACING_FT), [True] * 4)
    assert status.tolist() == ["today"]


def test_an_inactive_segment_lying_on_an_active_street_is_dropped():
    copy = shapely.LineString([(0.0, SPLIT_FT / 4), (SPACING_FT, SPLIT_FT / 4)])
    _, status, counts = _reference(_plus(SPACING_FT) + [copy], [True] * 4 + [False])
    assert status.tolist() == ["today"]
    assert counts == {"inactive_dropped": 1, "inactive_kept": 0}


def test_today_npz_round_trips_deterministically(tmp_path):
    city = City(xy=np.array([[6.0e6, 2.1e6], [6.0e6 + SPACING_FT, 2.1e6], [6.0e6, 2.1e6]]),
                status=np.array(["today", "today", "retired"]),
                lines=[np.array([[6.0e6, 2.1e6], [6.0e6 + SPACING_FT, 2.1e6]]),
                       np.array([[6.0e6, 2.1e6], [6.0e6, 2.1e6 + 100.0], [6.0e6 + 5.0, 2.1e6 + SPACING_FT]])])
    first, second = tmp_path / "a", tmp_path / "b"
    for root in (first, second):
        placeref.save_city(root, city, JOIN_FT, SPLIT_FT)
    assert (first / placeref.TODAY).read_bytes() == (second / placeref.TODAY).read_bytes()
    got = placeref.load_city(first)
    np.testing.assert_array_equal(got.xy, city.xy)
    assert got.status.tolist() == city.status.tolist() and got.status.dtype.kind == "U"
    assert len(got.lines) == 2
    for a, b in zip(got.lines, city.lines):
        np.testing.assert_array_equal(a, b)
