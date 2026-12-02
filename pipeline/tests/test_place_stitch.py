"""sfzmaps.place.stitch and stitched: the joint fit of a series' sheets to each other, untied sheets kept at their
rough start, and the stitched placements.

The made-up sheets and their 1921-measured numbers are in `place_synthetic.py`."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from place_synthetic import (OVERLAP_FT, SCALES, build, empty_evidence, far_sheet_at, small_bent_fit,
                             synth_chain, synth_layout, synth_one_line, synth_two_groups, tied_pair, two_far_apart,
                             two_tied_and_one_far, wide)
from sfzmaps.place import stitch, stitched


def _subset(ev, keep):
    keep = np.asarray(keep, bool)
    return stitch.Evidence(ev.name, [s for s, k in zip(ev.a, keep, strict=True) if k], ev.pa[keep],
                           [s for s, k in zip(ev.b, keep, strict=True) if k], ev.pb[keep], ev.shape[keep],
                           ev.chance_area_ft2[keep])


def keep_ties(ev, keep):
    """the ties for which keep(a, b, n) holds, n the tie's place among its pair's ties"""
    seen, flags = {}, []
    for a, b in zip(ev.a, ev.b, strict=True):
        n = seen.get((a, b), 0)
        seen[(a, b)] = n + 1
        flags.append(bool(keep(a, b, n)))
    return _subset(ev, flags)


def _linear(sim, shape):
    """(a, b, tx, ty) of a similarity: a = s cos turn, b = s sin turn, t = where the page centre lands"""
    h, w = shape
    c = sim.to_world([[(w - 1) / 2, (h - 1) / 2]])[0]
    return np.r_[sim.scale_ft_per_px * math.cos(sim.rotation_rad), sim.scale_ft_per_px * math.sin(sim.rotation_rad), c]


def linear_correction(fit, sheets, k):
    return _linear(fit.sims[k], sheets[k].shape) - _linear(sheets[k].stiff, sheets[k].shape)


def _recover(seed):
    sheets, ev, info = synth_layout(seed)
    stiff = stitch.fit_joint(sheets, [ev], bend=False)
    bent = stitch.fit_joint(sheets, [ev], bend=True, families=(0.5,))
    return {"fit": bent, "stiff": stiff, "planted": info["planted"], "correction": {k: linear_correction(bent, sheets, k) for k in sheets},
            "leaf": "E", "leaf_far_corner_px": info["far"]}


class _Recovered:
    def __init__(self):
        self._done = {}

    def __getitem__(self, seed):
        if seed not in self._done:
            self._done[seed] = _recover(seed)
        return self._done[seed]


@pytest.fixture(scope="session")
def recovered():
    return _Recovered()


@pytest.mark.parametrize("seed", range(5))
def test_the_joint_fit_recovers_a_measured_synthetic_layout(seed, recovered):
    r = recovered[seed]                    # fixture: synth_layout(seed) fitted stiff and bent, families=(0.5,)
    assert r["fit"].converged and r["stiff"].converged
    assert (r["fit"].weights["crossings"][~r["planted"]] >= 0.5).mean() >= 0.95
    far = r["fit"].bend_ft(r["leaf"], r["leaf_far_corner_px"][None])
    assert np.hypot(*far[0]) <= 0.1                               # no evidence: back to the sheet's own similarity
    for group in r["fit"].components:                             # the pin: corrections sum to zero per group
        d = np.array([r["correction"][k] for k in group])
        assert np.allclose(d.sum(0), 0.0, atol=1e-9 * np.abs(d).max())


PER_TIE_NOISE = ("the model's noise is per tie, but each crossing's reading noise is shared by every tie that uses it "
                 "(192 of 2,148 synthetic ends, 136 of 2,434 on 1921), so the fit explains shared noise as a short "
                 "bend and its noise falls to the floor, and the planted pairs' weights underflow to 0; the "
                 "per-crossing noise is ledger item Task 2b (design §16)")


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=PER_TIE_NOISE)
@pytest.mark.parametrize("seed", range(5))
def test_the_joint_fit_measures_the_bends_length_and_finds_the_chance_pairs(seed, recovered):
    r = recovered[seed]
    w = r["fit"].weights["crossings"]
    # every seed fails (seeds 0-3 the length; every seed the planted share and the smallest weight)
    assert (400.0 <= r["fit"].hyper.ell_ft <= 1600.0                # the overlaps measure the length (truth 800)
            and (w[r["planted"]] < 0.5).mean() >= 0.9
            and w.min() > 0.0)                                      # weighed, never dropped


def test_ties_along_one_line_fix_the_pair_and_leave_the_far_side_unbent():
    sheets, ev, truth = synth_one_line()           # 19 ties along 2,667 ft, 11 ft across (142210 / 149543)
    hold = stitch.Hyper(0.5, 800.0, 11.1 ** 2, {"crossings": 7.8 ** 2}, {"crossings": 0.05})
    fit = stitch.fit_joint(sheets, [ev], bend=True, hold=hold)
    far = fit.bend_ft("B", truth["b_px_4000_ft_across"][None])   # 5 ell across from the line
    assert np.hypot(*far[0]) <= 0.1 * 11.1


def test_a_sheet_the_ties_cannot_place_is_refused_by_name():
    sheets, ev = synth_chain()
    one = keep_ties(ev, lambda a, b, n: (a, b) != ("B", "C") or n == 0)     # C, tied, keeps a single tie
    with pytest.raises(ValueError, match="cannot be placed by its ties: C"):
        stitch.fit_joint(sheets, [one], bend=False)


def test_separate_groups_are_each_pinned_on_their_own():
    sheets, ev = synth_two_groups()                  # A-B and C-D, no tie between the groups
    fit = stitch.fit_joint(sheets, [ev], bend=False)
    assert fit.components == [["A", "B"], ["C", "D"]]
    for group in fit.components:
        d = np.array([linear_correction(fit, sheets, k) for k in group])
        assert np.allclose(d.sum(0), 0.0, atol=1e-9 * np.abs(d).max())


def test_a_stitched_sheet_goes_to_the_frame_and_back():
    fit, sheets = small_bent_fit()
    st = stitched.placements(fit, sheets)["A"]
    p = np.array([[10.0, 20.0], [1200.0, 3000.0], [2549.0, 3311.0]])
    assert np.abs(st.to_page(st.to_world(p)) - p).max() <= 1e-3
    # the stitched sheet is its similarity plus the exact bend at the grid's nodes, interpolated bilinearly (its
    # miss against the exact bend between nodes is the inherited grid's)
    g = float(stitched.GRID_SPACING)
    lo = np.floor(p / g) * g
    f = (p - lo) / g
    corners = [lo, lo + [g, 0.0], lo + [0.0, g], lo + [g, g]]
    weights = [(1 - f[:, 0]) * (1 - f[:, 1]), f[:, 0] * (1 - f[:, 1]), (1 - f[:, 0]) * f[:, 1], f[:, 0] * f[:, 1]]
    bilinear = sum(wt[:, None] * fit.bend_ft("A", c) for wt, c in zip(weights, corners, strict=True))
    assert np.allclose(st.to_world(p), fit.sims["A"].to_world(p) + bilinear, rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("bend, nu", [(False, None), (True, 0.5), (True, 1.5), (True, 2.5)])
def test_the_iteration_raises_its_bound_and_stops_by_its_own_rule_on_a_synthetic_layout(bend, nu):
    sheets, ev, _ = synth_layout(0)
    for r in stitch.run_family(sheets, [ev], bend, nu, which=[0]):
        F = np.array(r["trace"])
        assert r["converged"] and r["rounds"] < stitch.EM_ROUNDS             # stopped by its own rule
        # never down beyond float noise (the table's float precision, EM_REL of the bound)
        assert (np.diff(F) >= -stitch.EM_REL * np.abs(F[1:])).all()


def test_a_fit_that_reaches_the_guard_is_refused(monkeypatch):
    sheets, ev = synth_two_groups()
    monkeypatch.setattr(sys.modules[stitch.fit_joint.__module__], "EM_ROUNDS", 1)
    fit = stitch.fit_joint(sheets, [ev], bend=False)
    assert not fit.converged
    with pytest.raises(ValueError, match="did not converge"):
        stitched.placements(fit, sheets)
    with pytest.raises(ValueError, match="did not converge"):
        stitched.save(fit, {}, Path("unused"))
    with pytest.raises(ValueError, match="did not converge"):
        stitch.require_usable(fit)


@pytest.mark.parametrize("bend, nu", [(False, None), (True, 0.5), (True, 1.5), (True, 2.5)])
def test_the_bounds_gradient_is_the_numerical_one(bend, nu):
    wa, _ = wide(4.7)
    sheets, ev, _ = build({"A": (4.7, 0.0, 0.0), "B": (5.0, wa - OVERLAP_FT, 0.0)}, 6)
    prob = stitch._Problem(sheets, [ev])
    spec, _, _ = stitch._spec(prob, bend, None)
    lin = stitch._Lin(prob, np.arange(prob.n), [0, 1], [[0, 1]])
    fit = stitch._Fit(lin, bend, nu, spec)
    rng = np.random.default_rng(7)
    w = rng.uniform(0.0, 1.0, prob.n)
    w[:3] = 0.0                                                # weights of exactly 0 are part of the form
    logs = {k: rng.uniform(*spec.bounds[k]) * 0.5 + 0.25 * sum(spec.bounds[k]) for k in spec.keys}
    g = fit.state(logs, w, grad=True)["grad"]
    step = 1e-5                                                # test-only: a central difference's step (log units)
    for k in spec.keys:
        up, dn = dict(logs), dict(logs)
        up[k] += step
        dn[k] -= step
        num = (fit.theta_part(fit.state(up, w), w) - fit.theta_part(fit.state(dn, w), w)) / (2 * step)
        # test-only: the central difference's own truncation and rounding error at this step
        assert g[k] == pytest.approx(num, rel=1e-6, abs=1e-6)


# ----------------------------------------------------------------------------- untied sheets (design §12)

def test_an_untied_sheet_keeps_its_rough_start_and_the_others_are_fitted():
    sheets, ev = two_tied_and_one_far()       # synth_two_sheets plus "C" one page width east of B, no overlap
    fit = stitch.fit_joint(sheets, [ev], bend=True)
    assert fit.untied == ["C"] and fit.fitted and fit.converged
    assert fit.sims["C"] is sheets["C"].stiff                        # its rough start itself
    assert fit.sims["C"].as_dict() == sheets["C"].stiff.as_dict()
    assert not fit.bend_ft("C", np.array([[0.0, 0.0], [2549.0, 3311.0]])).any()
    assert not fit.corrections["C"].any()
    assert ["C"] in fit.components and ["A", "B"] in fit.components
    assert any(fit.sims[k].as_dict() != sheets[k].stiff.as_dict() for k in ("A", "B"))     # the tied ones moved
    placed = stitched.placements(fit, sheets)
    assert not placed["C"].bend.grid.any()


def test_with_no_tie_at_all_the_fit_is_skipped():
    sheets = two_far_apart()
    fit = stitch.fit_joint(sheets, [empty_evidence()], bend=True)
    assert not fit.fitted and not fit.bend and fit.untied == ["A", "C"]
    assert all(fit.sims[k] is sheets[k].stiff for k in sheets)
    assert fit.components == [["A"], ["C"]]
    stitch.require_usable(fit)                                       # nothing fitted, nothing to refuse
    placed = stitched.placements(fit, sheets)
    assert all(placed[k].sim is sheets[k].stiff and not placed[k].bend.grid.any() for k in sheets)


@pytest.fixture(scope="module")
def tied_pair_fit():
    """tied_pair and its bent fit (every family, nothing held)"""
    pair, ev = tied_pair()
    return pair, ev, stitch.fit_joint(pair, [ev], bend=True)


def test_an_untied_sheet_does_not_move_the_tied_sheets_fit(tied_pair_fit):
    # C at 5.4 ft/px (the layout's largest scale) has the widest page diagonal: counted, it would raise ell's bound
    pair, ev, alone = tied_pair_fit
    c = far_sheet_at(SCALES[-1])
    counted = stitch._bounds(stitch._Problem({**pair, "C": c}, [ev]))
    assert counted["ell_ft"][1] > alone.bounds["ell_ft"][1]           # so the guard below can fail
    with_c = stitch.fit_joint({**pair, "C": c}, [ev], bend=True)
    assert with_c.bounds == alone.bounds
    assert all(with_c.sims[k].as_dict() == alone.sims[k].as_dict() for k in ("A", "B"))
    assert with_c.loglik == alone.loglik
    assert all(np.array_equal(with_c.weights[k], alone.weights[k]) for k in alone.weights)


def test_the_starts_in_worker_processes_give_the_same_bits_twice(recovered, tmp_path):
    # the recovery fixture's bent fit of synth_layout(0) (its 9 starts run in worker processes), and the same again
    sheets, ev, _ = synth_layout(0)
    a, b = recovered[0]["fit"], stitch.fit_joint(sheets, [ev], bend=True, families=(0.5,))
    assert a.loglik == b.loglik and a.family_loglik == b.family_loglik
    assert [r["F"] for r in a.families["0.5"]["runs"]] == [r["F"] for r in b.families["0.5"]["runs"]]
    assert all(np.array_equal(a.weights[c], b.weights[c]) for c in a.weights)
    assert all(a.sims[k].as_dict() == b.sims[k].as_dict() for k in a.names)
    # and the saved record of the two runs is the same bytes, file for file
    for fit, name in ((a, "a"), (b, "b")):
        stitched.save(fit, stitched.placements(fit, sheets), tmp_path / name)
    written = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert written == sorted(p.name for p in (tmp_path / "b").iterdir()) and len(written) == len(sheets) + 2
    assert all((tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes() for f in written)


def test_a_fit_with_a_parameter_on_its_bound_is_refused_by_name(tied_pair_fit):
    _, _, fit = tied_pair_fit                       # no offset to fit: the starts' disagreement is all noise
    assert fit.converged
    with pytest.raises(ValueError, match="sigma_ft crossings on a bound"):
        stitch.require_usable(fit)


def test_a_converged_bent_fit_off_every_bound_is_passed_on():
    sheets, ev = synth_chain()                     # three sheets in a chain: no crossing is in two ties
    fit = stitch.fit_joint(sheets, [ev], bend=True)
    stitch.require_usable(fit)
    assert fit.converged and not fit.on_bound
