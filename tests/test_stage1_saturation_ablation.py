from dataclasses import replace
import unittest

import numpy as np
from scipy.optimize._numdiff import approx_derivative

from multilingual_megatron.experiments.thesis.stage1_fit import fit
from multilingual_megatron.experiments.thesis.stage1_fit.m6_size_duration_workflow import model
from multilingual_megatron.experiments.thesis.stage1_fit.size_duration_ablations import restricted_bounds
from multilingual_megatron.experiments.thesis.stage1_saturation.ablation import TieMap, TiedProfile, coordinates, portable


def fixture():
    rng = np.random.default_rng(60910)
    count = 120
    x = np.array([.35, .5, .27, .3, -.1, .04, .03, .01, -.02, -.01, .02, .1, .05, .03, .1])
    bounds = (*fit.initial_bounds("M6"), fit.OuterBound("zeta", 0., .5, "nonnegative"))
    n = np.exp(rng.uniform(np.log(5e7), np.log(8e8), count))
    d = np.exp(rng.uniform(np.log(1e7), np.log(2e9), count))
    k = rng.choice([1, 12, 50, 200], count)
    components = rng.dirichlet([2, 2, 2], count)*((k-1)*d)[:, None]
    p = fit.ProjectedProblem.from_arrays(y=np.ones(count), weights=np.full(count, 1/count),
        N=n, D=d, E=rng.choice([1, 4, 16, 32], count), K=k,
        language_ids=["a"]*60+["b"]*60, physical_floors=np.full(count, -8.),
        D_family=components[:, 0], D_script=components[:, 1], D_other=components[:, 2],
        regularization=fit.M5M6Regularization(strength=.01, m2_reference_objective=.0005))
    a, b, _, _ = model.terms(x, p)
    y = -3+.3*a+.7*b+rng.normal(0, .002, count)
    y[-1] += .2
    return replace(p, y=y), x, bounds


def test_equality_preserves_main_effect_and_composition_restriction():
    _, x, bounds = fixture()
    for name, expected in (("M5-ND", 10), ("M6-ND", 13)):
        box = restricted_bounds(bounds, name) if name == "M5-ND" else bounds
        mapping = TieMap(box)
        tied = mapping.expand(mapping.reduce(x))
        assert mapping.matrix.shape == (15, expected)
        assert tied[6] == tied[7] == .02
        assert tied[8] == tied[9] == -.015
        assert tied[10] == x[10] and tied[14] == x[14]
        shared = fit.shared_from_outer("M6", tied[:14])
        assert shared.phi_1 == shared.psi_1 == 0
        assert shared.phi_0 != 0 and shared.psi_0 != 0
        if name == "M5-ND":
            np.testing.assert_array_equal(tied[11:14], 0)


def test_reduced_profile_analytic_gradient_and_parent_parity():
    p, x, bounds = fixture()
    profile = model.Profile(p, .05)
    tied = TiedProfile(profile, bounds)
    z = tied.mapping.reduce(x)
    record, gradient, prediction, jac = tied.evaluate(z)
    original = profile.evaluate(tied.mapping.expand(z))
    assert record["objective"] == original[0]["objective"]
    np.testing.assert_array_equal(prediction, original[2])
    np.testing.assert_array_equal(jac, original[3] @ tied.mapping.matrix)
    numeric = approx_derivative(lambda v: tied.evaluate(v)[0]["objective"], z, abs_step=1e-6).ravel()
    np.testing.assert_allclose(gradient, numeric, atol=1e-8, rtol=1e-5)
    # The equality null removes only slope penalties, not the gamma_n ridge.
    full = tied.mapping.expand(z)
    expected = .01*.0005/2*(full[10]/.1)**2
    assert np.isclose(model.penalty(full, p)[0], expected, rtol=1e-14)
    np.testing.assert_allclose(coordinates(portable(record)), full, atol=1e-15, rtol=0)


def test_joint_reduction_gradient_without_inner_refitting():
    p, x, bounds = fixture()
    tied = TiedProfile(model.Profile(p, .05), bounds)
    z = tied.mapping.reduce(x)
    selected = tied.evaluate(z)[0]
    direct = model.Direct(tied.profile, selected, bounds)
    count = len(z)
    initial = np.r_[z, direct.initial[15:]]
    def objective(vector):
        full = np.r_[tied.mapping.expand(vector[:count]), vector[count:]]
        value, gradient, _, _ = direct.evaluate(full)
        return value, np.r_[tied.mapping.gradient(gradient[:15]), gradient[15:]]
    value, gradient = objective(initial)
    assert np.isclose(value, selected["objective"], atol=1e-13, rtol=0)
    numeric = approx_derivative(lambda v: objective(v)[0], initial, abs_step=1e-6).ravel()
    np.testing.assert_allclose(gradient, numeric, atol=1e-8, rtol=1e-5)


def test_optimizer_smoke_keeps_ties_and_improves_training_only():
    p, x, bounds = fixture()
    mapping = TieMap(bounds)
    x = mapping.expand(mapping.reduce(x))
    # One free scientific coordinate; close others only for a cheap fixture.
    local = tuple(fit.OuterBound(b.name, float(v)-1e-10, float(v)+1e-10, b.kind)
                  if b.name != "zeta" else b for b, v in zip(bounds, x))
    tied = TiedProfile(model.Profile(p, .05), local)
    initial = tied.evaluate(tied.mapping.reduce(x))[0]["objective"]
    selected = tied.run(x)
    assert selected["success"], selected
    assert selected["objective"] <= initial+1e-12
    assert selected["coordinates"][6] == selected["coordinates"][7]
    result = tied.direct(selected)
    assert result["success"], result
    assert model.equivalence(selected, result, p)["equivalent"]


def load_tests(loader, standard_tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(function) for name, function in globals().items()
                              if name.startswith("test_"))
