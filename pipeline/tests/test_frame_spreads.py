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
    # held-out selection may add a spike on another draw: the dominant component must carry the spread, any other
    # component no more than a few values' worth of weight
    top = int(np.argmax(fam.weights))
    assert share == 0.0 and fam.weights[top] > 1 - 5 / SIDES
    assert abs(fam.means[top] - SIDE_MEAN) < 3 * SIDE_SD / np.sqrt(SIDES)
    assert 0.8 * SIDE_SD < fam.sds[top] < 1.2 * SIDE_SD


def _plain_em(x, k):
    """Reference: plain EM steps (no extrapolation) from the same start until the log likelihood stops rising."""
    n = len(x)
    floor = n * np.spacing(np.abs(x).max())
    theta = np.r_[np.full(k, 1.0 / k), np.quantile(x, (np.arange(k) + 0.5) / k), np.full(k, spreads._robust_sd(x))]
    prev = -np.inf
    while True:
        nxt, ll = spreads._em_step(theta, x, None, k, floor)
        if not ll > prev:
            return theta_prev, prev
        theta_prev, prev, theta = theta, ll, nxt


def test_accelerated_em_reaches_the_plain_em_fit():
    # two side populations a frame-rule width apart (table: 5 px rule, 15 px bar 10 px further out), side spread 9.5
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(SIDE_MEAN, SIDE_SD, 120), rng.normal(SIDE_MEAN + 30.0, SIDE_SD, 54)]
    theta, ll_plain = _plain_em(x, 2)
    fam, share, ll = spreads._em(x, None, 2)
    assert share == 0.0 and ll >= ll_plain
    np.testing.assert_allclose(fam.weights, theta[:2], atol=1e-6)
    np.testing.assert_allclose(fam.means, theta[2:4], atol=1e-4)
    np.testing.assert_allclose(fam.sds, theta[4:6], atol=1e-4)


def test_tied_values_take_fewer_components_not_a_crash():
    # offsets read to whole px can tie: two values only, a second Gaussian would sit on one of them (unbounded)
    x = np.r_[np.zeros(87), np.full(87, 10.0)]
    assert spreads._em(x, None, 2) is None
    fam, share = spreads.fit_family(x, np.arange(SIDES) % 4, "px")
    assert len(fam.weights) == 1 and share == 0.0
    assert abs(fam.means[0] - 5.0) < 1e-9 and abs(fam.sds[0] - 5.0) < 1e-9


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
