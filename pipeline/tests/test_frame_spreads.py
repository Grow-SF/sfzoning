"""The measured families (`spreads`): one Gaussian, or a mixture whose count is chosen by held-out likelihood, with an
estimated "elsewhere" share, and the border model that stores them. Every number below is a row of the plan's
"Measured values the tests draw from" table."""
import dataclasses
import json
import math

import numpy as np
import pytest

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


def test_a_fold_whose_fit_collapses_is_scored_with_fewer_components():
    # the fitted arc's case (Task 5, 72 fillets in 4 folds): its largest tail values sit in single folds, so holding
    # out one of them leaves a lone tail value and the two-component fit collapses onto it. That fold is scored with
    # its best valid fit of fewer components; the other folds still choose the count
    rng = np.random.default_rng(1)
    x = np.r_[rng.normal(SIDE_MEAN, SIDE_SD, SIDES), 500.0, 520.0]
    g = np.r_[np.arange(SIDES) % 4, 0, 1]
    assert spreads._em(x[g != 0], None, 2) is None and spreads._em(x[g != 1], None, 2) is None
    fam, _ = spreads.fit_family(x, g, "px")
    assert len(fam.weights) >= 2 and max(fam.means) > 400


def test_the_predictive_of_few_sizes_is_the_student_t():
    # the next of n sizes measured (log shares): a Student-t with n - d degrees of freedom about their mean, scale
    # matrix S (n + 1) / (n (n - d)), S their scatter (d = 1: n - 1 df, scale sd sqrt(1 + 1 / n)); the depths are
    # the table row "box depths" (shares 0.109 / 0.117, 0.195 / 0.243 and 0.214 / 0.214 of the long side)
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
    assert spreads.Predictive.of(two[:2], "log share") is None      # two boxes cannot carry a 2-d spread


def test_a_familys_log_density_is_the_log_of_its_weighted_component_densities():
    # every measured family (one to four Gaussians), from the middle of a component out to its far tails, where each
    # component's density underflows on its own (the sum is taken about its largest term), and at +-inf
    from scipy.special import logsumexp
    from scipy.stats import norm
    m = measured_model()
    x = np.r_[np.linspace(-3e3, 3e3, 2001), -1e6, 1e6, -np.inf, np.inf]
    for name in spreads.BorderModel.FAMILIES:
        fam = getattr(m, name)
        want = logsumexp(np.log(fam.weights) + norm.logpdf(x[:, None], fam.means, fam.sds), axis=1)
        got = fam.logpdf(x)
        assert np.allclose(got, want, rtol=1e-13, atol=0.0), name
        assert float(fam.logpdf(np.float64(x[7]))) == got[7]  # a single value as an array of one


def _year_model():
    """The measured model with every year field set (illustrative values, not measured: the test is of the JSON form
    only)."""
    import dataclasses
    return dataclasses.replace(
        measured_model(), side_off=0.21, year_size=spreads.Family("px", (0.8, 0.2), (0.0, 1.5), (2.5, 9.0)),
        free_width=spreads.Predictive.of(np.log([0.84, 0.86, 0.9, 0.81]), "log share"),
        free_height=spreads.Predictive.of(np.log([0.88, 0.8, 0.85]), "log share"), exception_share=0.5 / 52)


def test_border_model_json_round_trip_with_year_fields():
    m = _year_model()
    assert spreads.BorderModel.from_json(json.loads(json.dumps(m.to_json()))) == m


def test_border_model_json_round_trips_every_overhang_form():
    # the overhang as ruling C's Student-t (a Predictive), a mixture on log o (a Family on log px), or the year
    # model's posterior predictive on fixed cells of o (an OverhangTable: a cell with no mass, and mass beyond)
    table = spreads.OverhangTable((0.0, 1e-15, 2.0, 40.0, 9000.0), (-80.5, -math.inf, -0.2, -1.9), -6.25)
    for hp in (spreads.Predictive("log px", 9.0, (3.8,), ((3.24,),)),
               spreads.Family("log px", (0.7, 0.3), (3.9, 4.4), (1.1, 1.6)), table):
        m = dataclasses.replace(_year_model(), overhang=hp)
        back = spreads.BorderModel.from_json(json.loads(json.dumps(m.to_json(), allow_nan=False)))
        assert back == m and type(back.overhang) is type(hp)


def test_saved_overhangs_load_with_identical_numbers():
    # models saved before the table form: a Student-t and a mixture overhang load bit for bit as they were written
    d = _year_model().to_json()
    t = {"scale": "log px", "df": 9.0, "mean": [3.7994447140441316], "cov": [[3.244549493755933]]}
    f = {"scale": "log px", "weights": [0.25, 0.75], "means": [3.871809537023653, 4.4], "sds": [1.92, 0.1]}
    hp = spreads.BorderModel.from_json({**d, "overhang": t}).overhang
    assert type(hp) is spreads.Predictive and hp.to_json() == t
    hp = spreads.BorderModel.from_json({**d, "overhang": f}).overhang
    assert type(hp) is spreads.Family and hp.to_json() == f


def test_an_overhang_table_holds_its_mass_and_quantiles():
    table = spreads.OverhangTable((0.0, 1.0, 10.0, 100.0), tuple(np.log([0.1, 0.5, 0.3])), math.log(0.1))
    assert table.total() == pytest.approx(1.0, abs=1e-15)
    assert table.quantile(0.05) == pytest.approx(0.5)  # the first cell's mass even in o
    assert table.quantile(0.35) == pytest.approx(math.sqrt(10.0))  # the others' even in log o
    assert math.isinf(table.quantile(0.95))  # beyond the last edge
    with pytest.raises(ValueError):
        spreads.OverhangTable((1.0, 2.0), (0.0,), -math.inf)  # edges start at 0
    with pytest.raises(ValueError):
        spreads.OverhangTable((0.0, 2.0), (0.0, 0.0), -math.inf)  # one more edge than cells


def test_old_model_json_loads_without_year_fields():
    d = measured_model().to_json()
    for k in ("side_off", "year_size", "free_width", "free_height", "exception_share"):
        d.pop(k, None)
    m = spreads.BorderModel.from_json(d)
    assert m.side_off == 0.0 and m.year_size is None
    assert m.free_width is None and m.free_height is None and m.exception_share == 0.0
