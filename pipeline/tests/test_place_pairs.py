"""sfzmaps.place.pairs: the crossings two overlapping sheets both drew, paired from their rough starts seam by seam.

The matcher table is the fixture table, 2000 p08's last band. The made-up sheets and their 1921-measured numbers are in
`place_synthetic.py`. Since 2026-11-30 the pairing is the seam's likelihood (`seam`), not the rough start's matcher: the
shared-crossings test went with `pairs.shared_crossings` (its job, pairing the same printed crossing, is now
`test_place_seam.py`'s), and a tie's disc is its acceptance disc, no longer 4 broad spreads."""
import json

import numpy as np
import pytest
import shapely

from place_synthetic import OFFSET_FT, allowance_table, synth_two_sheets
from sfzmaps.place import fingerprint, pairs
from sfzmaps.place.similarity import Similarity


def test_pairs_are_made_from_the_stiff_starts_and_carry_their_acceptance_disc():
    # two sheets, the same 30 ground crossings on a 277 ft grid; b's rough start 40 ft east of the truth
    sheets, truth = synth_two_sheets(offset_ft=(40.0, 0.0))
    cvec = fingerprint.cells_vec(allowance_table())
    ties = [t for s in pairs.pair_seams(sheets, cvec) for t in s.ties]
    assert len(ties) >= 27 and all(t.a < t.b for t in ties)              # an edge one may be left out
    assert all(truth[(t.a, t.i)] == truth[(t.b, t.j)] for t in ties)     # each tie is one ground crossing
    assert all(t.disc_ft > 0 for t in ties)


def test_separate_groups_of_sheets_are_found():
    ties = [pairs.Tie("A", 0, "B", 0, np.zeros(2), np.zeros(2), 1.0),
            pairs.Tie("C", 0, "D", 0, np.zeros(2), np.zeros(2), 1.0)]
    assert pairs.components(["A", "B", "C", "D", "E"], ties) == [["A", "B"], ["C", "D"], ["E"]]


def test_pair_seams_does_not_depend_on_the_order_of_sheets_and_its_rows_are_strict_json():
    sheets, _ = synth_two_sheets(offset_ft=OFFSET_FT)
    cvec = fingerprint.cells_vec(allowance_table())
    one, two = pairs.pair_seams(sheets, cvec), pairs.pair_seams(dict(reversed(list(sheets.items()))), cvec)
    text = [json.dumps(pairs.seam_rows(s), sort_keys=True, allow_nan=False) for s in (one, two)]
    assert text[0] == text[1] and pairs.tie_rows([t for s in pairs.pair_seams(sheets, cvec) for t in s.ties]) == \
        pairs.tie_rows([t for s in two for t in s.ties])
    row = pairs.seam_rows(one)[0]
    assert {"a", "b", "status", "crossings_a", "crossings_b", "search_radius_ft", "ties", "from_a", "from_b",
            "spacing_ft", "disc_set_by"} == set(row)
    assert set(row["from_a"]) == set(row["from_b"]) == {"offset_ft", "turn_deg", "scale", "pi", "loglik",
                                                        "margin_nats", "rival_offset_ft", "rounds"}
    assert row["ties"] == len(one[0].ties) and sum(row["disc_set_by"].values()) == row["ties"]


# --- a footprint's rings stay closed (pairs.carry) ------------------------------------------------------------------
# 1929 p12 (Section 8), as warp-1929 met it on 2026-12-01: its kept paper is the page less a legend box (a hole), and
# under its rough start (Similarity below) numpy's `@` gave the hole's first and last points, the same page px, world
# positions 4.7e-10 ft apart, so GEOS refused the footprint.  Whether `@` does that depends on the machine, so the map
# here does it on purpose: one ulp on the last row, the hole's closing point.
P12_START = Similarity(2.72601324056136, 0.7615512486435787, np.array([6004670.498269834, 2110351.8829290643]))
P12_PAGE = [(0, 0), (5400, 0), (5400, 4127), (0, 4127), (0, 0)]                     # its frame cut's shape
P12_LEGEND = [(3693, 2793), (4850, 2778), (4859, 3462), (3702, 3477), (3693, 2793)]  # its kept paper's hole


def _last_row_one_ulp_off(to_ft):
    def f(xy):
        w = np.array(to_ft(xy), float)
        w[-1, 1] = np.nextafter(w[-1, 1], np.inf)
        return w
    return f


def test_a_footprint_whose_map_leaves_a_ring_one_ulp_open_is_closed():
    kept = shapely.Polygon(P12_PAGE, [P12_LEGEND])
    off = _last_row_one_ulp_off(P12_START.to_world)
    sheet = pairs.SheetIn("1929/p12", np.zeros((0, 2)), P12_START, (4127, 5400), kept)
    foot = sheet.foot(off)
    assert foot.is_valid and len(foot.interiors) == 1
    want = off(shapely.get_coordinates(kept))
    got = shapely.get_coordinates(foot)
    assert np.array_equal(got[:-1], want[:-1])            # every point as the map gives it but the hole's closing one,
    assert np.array_equal(got[-1], got[len(P12_PAGE)])    # which is the hole's first point
    assert foot.area == pytest.approx(kept.area * P12_START.scale_ft_per_px ** 2, rel=1e-12)


def test_carry_leaves_a_map_that_closes_its_rings_as_it_is():
    kept = shapely.MultiPolygon([shapely.Polygon(P12_PAGE), shapely.Polygon(
        [(6000, 0), (9000, 0), (9000, 3000), (6000, 3000), (6000, 0)], [P12_LEGEND])])
    exact = lambda xy: xy * 2.5 + np.array([10.0, -20.0])  # noqa: E731  (elementwise: equal rows, equal results)
    assert np.array_equal(shapely.get_coordinates(pairs.carry(kept, exact)),
                          shapely.get_coordinates(shapely.transform(kept, exact)))


def test_carry_closes_each_ring_of_each_part():
    kept = shapely.MultiPolygon([shapely.Polygon(P12_PAGE, [P12_LEGEND]), shapely.Polygon(
        [(6000, 0), (9000, 0), (9000, 3000), (6000, 3000), (6000, 0)], [[(7000, 1000), (8000, 1000), (8000, 2000),
                                                                        (7000, 1000)]])])
    def every_closing_row_off(xy):
        w = np.array(P12_START.to_world(xy), float)
        w[[4, 9, 14, 18]] += 1e-6                          # the last row of each of the four rings
        return w
    foot = pairs.carry(kept, every_closing_row_off)
    assert foot.is_valid and len(foot.geoms) == 2
    assert all(np.array_equal(r.coords[0], r.coords[-1])
               for g in foot.geoms for r in (g.exterior, *g.interiors))
