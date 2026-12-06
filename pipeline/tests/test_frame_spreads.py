"""`spreads`: family fits (count by held-out likelihood, "elsewhere" share), the Student-t predictive, the border
model's JSON. Spreads are drawn about the side offsets measured on the training frames."""
import dataclasses
import json
import math

import numpy as np
import pytest
from scipy.special import logsumexp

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
        nxt, ll = spreads._em_step(theta, x, None, k, floor, np.ones(len(x)))
        if not ll > prev:
            return theta_prev, prev
        theta_prev, prev, theta = theta, ll, nxt


def test_accelerated_em_reaches_the_plain_em_fit():
    # two side populations 30 px apart (a rule and the bar outside it)
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(SIDE_MEAN, SIDE_SD, 120), rng.normal(SIDE_MEAN + 30.0, SIDE_SD, 54)]
    theta, ll_plain = _plain_em(x, 2)
    fam, share, ll = spreads._em(x, None, 2, np.ones(len(x)))
    assert share == 0.0 and ll >= ll_plain
    np.testing.assert_allclose(fam.weights, theta[:2], atol=1e-6)
    np.testing.assert_allclose(fam.means, theta[2:4], atol=1e-4)
    np.testing.assert_allclose(fam.sds, theta[4:6], atol=1e-4)


def test_tied_values_take_fewer_components_not_a_crash():
    # two distinct values: a second Gaussian would collapse onto one
    x = np.r_[np.zeros(87), np.full(87, 10.0)]
    assert spreads._em(x, None, 2, np.ones(len(x))) is None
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
    for k in (0, 1):
        assert spreads._em(x[g != k], None, 2, np.ones(int((g != k).sum()))) is None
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
        free_height=spreads.Predictive.of(np.log([0.88, 0.8, 0.85]), "log share"), overhang=table)
    assert spreads.BorderModel.from_json(json.loads(json.dumps(m.to_json(), allow_nan=False))) == m
    # the other lines' counts in either form (a share or a length), the year size as a log ratio shared per year
    m = dataclasses.replace(m, cover_near=spreads.BetaMix((0.4, 0.6), (0.5, 300.0), (2.0, 1.5)),
                            cover_far=spreads.LengthMix((1.0,), (6.4,), (0.9,)),
                            year_size=spreads.Family("log ratio", (1.0,), (0.0,), (0.004,)), year_sharing="year")
    assert spreads.BorderModel.from_json(json.loads(json.dumps(m.to_json(), allow_nan=False))) == m


# the measured frame-rule coverage mixture (`synthetic_frame.COVER_FRAME`): most rules near-whole but spread to short
# pieces, a third whole; spans as measured on the training sides, 1818 .. 6205 columns
FRAME_MIX = ((0.664, 0.5626, 0.0778), (0.336, 265.1, 0.4625))
SPANS = (1818, 6205)


def _draw(rng, size):
    """`size` sides: each share drawn from FRAME_MIX, each span uniform over SPANS, k ~ Binomial(n, share)."""
    comp = rng.choice(2, size, p=[r[0] for r in FRAME_MIX])
    share = rng.beta(np.array([r[1] for r in FRAME_MIX])[comp], np.array([r[2] for r in FRAME_MIX])[comp])
    n = rng.integers(SPANS[0], SPANS[1] + 1, size)
    return rng.binomial(n, share), n


def test_a_beta_mixtures_log_chance_is_the_beta_binomials():
    from scipy.stats import betabinom
    w, a, b = zip(*FRAME_MIX)
    mix = spreads.BetaMix(w, a, b)
    k, n = np.array([0, 3, 900, 1817, 1818, 6000]), np.array([1818, 1818, 1818, 1818, 1818, 6205])
    want = logsumexp([math.log(wj) + betabinom.logpmf(k, n, aj, bj) for wj, aj, bj in FRAME_MIX], axis=0)
    np.testing.assert_allclose(mix.logpmf(k, n), want, rtol=1e-9)


def test_a_drawn_beta_mixture_is_recovered_by_held_out_likelihood():
    # 600 drawn sides in 4 page folds; on 5000 fresh draws the fit loses under half the log chance per side that the
    # best single Beta loses against the drawn mixture (measured: 0.002-0.023 against 0.08-0.10 nats over 4 draws)
    rng = np.random.default_rng(3)
    k, n = _draw(rng, 600)
    mix, on = spreads.fit_beta_mix(k, n, np.arange(len(k)) % 4)
    one, one_on = spreads.fit_beta_mix(k, n, np.zeros(len(k)))      # one group: one Beta
    assert on["components"] >= 2 and on["values"] == 600 and one_on["components"] == 1
    w, a, b = zip(*FRAME_MIX)
    truth = spreads.BetaMix(w, a, b)
    kt, nt = _draw(rng, 5000)
    lost, lost_one = (float((truth.logpmf(kt, nt) - m.logpmf(kt, nt)).mean()) for m in (mix, one))
    assert lost < lost_one / 2


def test_a_length_mixtures_chances_sum_to_one_over_every_count_of_a_span():
    # lengths log-normal, cut at the span: P(k | n) over k = 1 .. n sums to 1 at any n, and a line longer than the
    # span is whole
    mix = spreads.LengthMix((0.5, 0.3, 0.2), (5.3, 7.5, 3.0), (0.6, 0.4, 1.5))
    for n in (40, 1818, 6205):
        k = np.arange(1, n + 1)
        assert float(logsumexp(mix.logpmf(k, n))) == pytest.approx(0.0, abs=1e-9)
    assert float(mix.logpmf(500, 500)) > float(mix.logpmf(499, 500))


def test_a_drawn_length_mixture_is_recovered_by_held_out_likelihood():
    # 1500 lines in 4 folds, two log-normal lengths (median 200 and 1800 px) cut by spans of 1818 .. 6205: the count
    # comes out two and each median within 10%
    rng = np.random.default_rng(5)
    comp = rng.random(1500) < 0.6
    n = rng.integers(SPANS[0], SPANS[1] + 1, 1500)
    k = np.clip(np.round(np.exp(rng.normal(np.where(comp, math.log(200), math.log(1800)), 0.5))), 1, n)
    mix, rec = spreads.fit_length_mix(k, n, np.arange(1500) % 4)
    assert rec["components"] == 2
    got = sorted(math.exp(m) for m in mix.means)
    assert got[0] == pytest.approx(200, rel=0.1) and got[1] == pytest.approx(1800, rel=0.1)


def test_a_weight_counts_as_that_many_copies():
    # weights 2 and 1 fit the family that the values repeated fit: a family, a Beta mixture, a length mixture
    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(0.0, 1.0, 60), rng.normal(5.0, 2.0, 40)]
    g = np.arange(100) % 4
    wt = np.where(np.arange(100) % 3 == 0, 2.0, 1.0)
    rep = wt.astype(int)
    a = spreads.fit_family(x, g, "px", weights=wt)[0]
    b = spreads.fit_family(np.repeat(x, rep), np.repeat(g, rep), "px")[0]
    np.testing.assert_allclose(a.means, b.means, rtol=1e-6)
    np.testing.assert_allclose(a.sds, b.sds, rtol=1e-6)
    n = rng.integers(500, 900, 100)
    k = np.clip(rng.binomial(n, 0.4), 1, n)
    for fit in (spreads.fit_beta_mix, spreads.fit_length_mix):
        a = fit(k, n, g, wt)[0]
        b = fit(np.repeat(k, rep), np.repeat(n, rep), np.repeat(g, rep))[0]
        assert float(a.logpmf(k, n).sum()) == pytest.approx(float(b.logpmf(k, n).sum()), abs=1e-3)
