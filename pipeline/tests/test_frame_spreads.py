"""`spreads`: family fits (count by held-out likelihood, "elsewhere" share), the Student-t predictive, the border
model's JSON. Spreads are drawn about the side offsets measured on the training frames."""
import dataclasses
import json
import math

import numpy as np

from sfzmaps.frame import spreads
from synthetic_frame import gaussian, measured_model

# fitted side about the labelled side, measured: median +1.9 px (inward), robust sd 9.5 px, 174 rule sides
SIDE_MEAN, SIDE_SD, SIDES = 1.9, 9.5, 174


def test_one_gaussian_is_recovered_from_the_measured_side_spread():
    rng = np.random.default_rng(0)
    x = rng.normal(SIDE_MEAN, SIDE_SD, SIDES)
    fam, share = spreads.fit_family(x, np.arange(SIDES) % 4, "px")
    # another component, if any, carries at most a few values' weight
    top = int(np.argmax(fam.weights))
    assert share == 0.0 and fam.weights[top] > 1 - 5 / SIDES
    assert abs(fam.means[top] - SIDE_MEAN) < 3 * SIDE_SD / np.sqrt(SIDES)
    assert 0.8 * SIDE_SD < fam.sds[top] < 1.2 * SIDE_SD


def _plain_em(x, k):
    """Plain EM (no SQUAREM) from `_em`'s start until the log likelihood stops rising."""
    n = len(x)
    floor = n * np.spacing(np.abs(x).max())
    theta = np.r_[np.full(k, 1.0 / k), np.quantile(x, (np.arange(k) + 0.5) / k), np.full(k, spreads._robust_sd(x))]
    prev, theta_prev = -np.inf, theta
    while True:
        nxt, ll = spreads._em_step(theta, x, None, k, floor)
        if not ll > prev:
            return theta_prev, prev
        theta_prev, prev, theta = theta, ll, nxt


def test_accelerated_em_reaches_the_plain_em_fit():
    # two side populations 30 px apart (a rule and the bar outside it)
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(SIDE_MEAN, SIDE_SD, 120), rng.normal(SIDE_MEAN + 30.0, SIDE_SD, 54)]
    theta, ll_plain = _plain_em(x, 2)
    fam, share, ll = spreads._em(x, None, 2)
    assert share == 0.0 and ll >= ll_plain
    np.testing.assert_allclose(fam.weights, theta[:2], atol=1e-6)
    np.testing.assert_allclose(fam.means, theta[2:4], atol=1e-4)
    np.testing.assert_allclose(fam.sds, theta[4:6], atol=1e-4)


def test_tied_values_take_fewer_components_not_a_crash():
    # two distinct values: a second Gaussian would collapse onto one
    x = np.r_[np.zeros(87), np.full(87, 10.0)]
    assert spreads._em(x, None, 2) is None
    fam, share = spreads.fit_family(x, np.arange(SIDES) % 4, "px")
    assert len(fam.weights) == 1 and share == 0.0
    assert abs(fam.means[0] - 5.0) < 1e-9 and abs(fam.sds[0] - 5.0) < 1e-9


def test_the_measured_tails_take_a_second_component():
    # 166 sides from the side spread, 8 from N(0, 60 px)
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(SIDE_MEAN, SIDE_SD, 166), rng.normal(0.0, 60.0, 8)]
    fam, _ = spreads.fit_family(x, np.arange(SIDES) % 4, "px")
    one = gaussian("px", SIDE_MEAN, SIDE_SD)
    assert len(fam.weights) >= 2
    assert fam.logpdf(np.array([75.0]))[0] > one.logpdf(np.array([75.0]))[0] + 10


def test_the_elsewhere_share_is_estimated_not_typed():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(SIDE_MEAN, SIDE_SD, 900), rng.uniform(-2000, 2000, 100)]
    fam, share = spreads.fit_family(x, np.arange(1000) % 4, "px", background=np.full(1000, 1 / 4000))
    assert abs(share - 0.1) < 0.03 and 0.8 * SIDE_SD < fam.sds[int(np.argmax(fam.weights))] < 1.2 * SIDE_SD


def test_a_fold_whose_fit_collapses_is_scored_with_fewer_components():
    # as with the fitted arcs: holding out fold 0 or 1 leaves one tail value, and two components collapse onto it
    rng = np.random.default_rng(1)
    x = np.r_[rng.normal(SIDE_MEAN, SIDE_SD, SIDES), 500.0, 520.0]
    g = np.r_[np.arange(SIDES) % 4, 0, 1]
    assert spreads._em(x[g != 0], None, 2) is None and spreads._em(x[g != 1], None, 2) is None
    fam, _ = spreads.fit_family(x, g, "px")
    assert len(fam.weights) >= 2 and max(fam.means) > 400


def test_the_predictive_of_few_sizes_is_the_student_t():
    # against scipy's t and multivariate_t at the formula's df and scale (d = 1: scale sd sqrt(1 + 1 / n))
    from scipy import stats
    two = np.log([[0.109, 0.117], [0.195, 0.243], [0.214, 0.214], [0.214, 0.195]])
    one = two[:3, 0]
    n, sd = len(one), one.std(ddof=1)
    x = np.linspace(-3, 0, 7)
    assert np.allclose(spreads.Predictive.of(one, "log share").logpdf(x),
                       stats.t.logpdf(x, n - 1, one.mean(), sd * np.sqrt(1 + 1 / n)))
    n, d = two.shape
    S = (two - two.mean(0)).T @ (two - two.mean(0))
    ref = stats.multivariate_t(two.mean(0), S * (n + 1) / (n * (n - d)), df=n - d)
    pts = np.array([[-1.5, -1.5], [-2.0, -1.2], [-1.0, -1.9]])
    assert np.allclose(spreads.Predictive.of(two, "log share").logpdf(pts), ref.logpdf(pts))
    assert spreads.Predictive.of(two[:2], "log share") is None  # n <= d


def test_a_familys_log_density_is_the_log_of_its_weighted_component_densities():
    # every measured family, out to tails where each component underflows alone, and at +-inf
    from scipy.special import logsumexp
    from scipy.stats import norm
    m = measured_model()
    x = np.r_[np.linspace(-3e3, 3e3, 2001), -1e6, 1e6, -np.inf, np.inf]
    for name in spreads.BorderModel.FAMILIES:
        fam = getattr(m, name)
        if fam is None:
            continue
        want = logsumexp(np.log(fam.weights) + norm.logpdf(x[:, None], fam.means, fam.sds), axis=1)
        got = fam.logpdf(x)
        assert np.allclose(got, want, rtol=1e-13, atol=0.0), name
        assert float(fam.logpdf(np.float64(x[7]))) == got[7]  # a scalar


def test_border_model_round_trips_through_json():
    # every field set; the overhang has a -inf cell and a finite mass beyond (JSON stores -inf as null)
    table = spreads.OverhangTable((0.0, 1e-15, 2.0, 40.0, 9000.0), (-80.5, -math.inf, -0.2, -1.9), -6.25)
    m = dataclasses.replace(
        measured_model(), side_off=0.21, year_size=spreads.Family("px", (0.8, 0.2), (0.0, 1.5), (2.5, 9.0)),
        free_width=spreads.Predictive.of(np.log([0.84, 0.86, 0.9, 0.81]), "log share"),
        free_height=spreads.Predictive.of(np.log([0.88, 0.8, 0.85]), "log share"), exception_share=0.5 / 52,
        overhang=table)
    assert spreads.BorderModel.from_json(json.loads(json.dumps(m.to_json(), allow_nan=False))) == m
