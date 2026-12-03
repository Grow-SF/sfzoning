"""The measured families (`spreads`): one Gaussian, or a mixture whose count is chosen by held-out likelihood, with an
estimated "elsewhere" share, and the border model that stores them. Every number below is a row of the plan's
"Measured values the tests draw from" table."""
import json

import numpy as np

from sfzmaps.frame import spreads
from synthetic_frame import measured_model

# table row "fitted side about the labelled side": median +1.9 px (inward), robust sd 9.5 px, 174 rule sides
SIDE_MEAN, SIDE_SD, SIDES = 1.9, 9.5, 174


def test_one_gaussian_is_recovered_from_the_measured_side_spread():
    rng = np.random.default_rng(0)
    x = rng.normal(SIDE_MEAN, SIDE_SD, SIDES)                      # quick try: 174 rule sides
    fam, share = spreads.fit_family(x, np.arange(SIDES) % 4, "px")
    assert len(fam.weights) == 1 and share == 0.0
    assert abs(fam.means[0] - SIDE_MEAN) < 3 * SIDE_SD / np.sqrt(SIDES)
    assert 0.8 * SIDE_SD < fam.sds[0] < 1.2 * SIDE_SD


def test_the_measured_tails_take_a_second_component():
    # quick try: p5 -20.4 / p95 +22.5 but p1 -74.0 / p99 +75.1
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(SIDE_MEAN, SIDE_SD, 166), rng.normal(0.0, 60.0, 8)]
    fam, _ = spreads.fit_family(x, np.arange(SIDES) % 4, "px")
    one = spreads.Family.gaussian("px", SIDE_MEAN, SIDE_SD)
    assert len(fam.weights) >= 2
    assert fam.logpdf(np.array([75.0]))[0] > one.logpdf(np.array([75.0]))[0] + 10


def test_the_elsewhere_share_is_estimated_not_typed():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(SIDE_MEAN, SIDE_SD, 900), rng.uniform(-2000, 2000, 100)]
    fam, share = spreads.fit_family(x, np.arange(1000) % 4, "px", background=np.full(1000, 1 / 4000))
    assert abs(share - 0.1) < 0.03 and 0.8 * SIDE_SD < fam.sds[int(np.argmax(fam.weights))] < 1.2 * SIDE_SD


def test_border_model_round_trips_through_json():
    m = measured_model()          # the "Measured values" table as a BorderModel
    assert spreads.BorderModel.from_json(json.loads(json.dumps(m.to_json()))) == m
