"""Automated mathematical verification tests for the symmetric two-player
Game of Chicken model.
"""
import math
import pytest

from intersection_game_simulation import (
    C_BASE,
    D_BASE,
    W_BASE,
    comparative_statics_derivatives,
    equilibrium_go_probability,
    expected_equilibrium_payoff,
    joint_action_probabilities,
    pure_nash_equilibria,
    validate_parameters,
)

VALID_TRIPLES = [
    (C_BASE, D_BASE, W_BASE),
    (1.5, 1.0, 2.0),
    (20.0, 1.0, 2.0),
    (5.0, 0.25, 2.0),
    (5.0, 4.0, 2.0),
    (5.0, 1.0, 0.5),
    (5.0, 1.0, 8.0),
    (10.0, 3.0, 1.0),   # strict textbook Chicken ranking W < D
    (1.01, 1.0, 0.01),  # boundary-near valid positive parameters
]


def test_baseline_values():
    p = equilibrium_go_probability(5.0, 1.0, 2.0)
    assert math.isclose(p, 1.0 / 3.0, rel_tol=1e-12, abs_tol=1e-12)

    probs = joint_action_probabilities(p)
    assert math.isclose(probs["Go/Go"], 1.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(probs["Go/Yield"], 2.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(probs["Yield/Go"], 2.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(probs["Yield/Yield"], 4.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(sum(probs.values()), 1.0, rel_tol=1e-12)

    u = expected_equilibrium_payoff(5.0, 1.0, 2.0)
    assert math.isclose(u, -5.0 / 3.0, rel_tol=1e-12)


@pytest.mark.parametrize("C,D,W", VALID_TRIPLES)
def test_pure_equilibria(C, D, W):
    eq = pure_nash_equilibria(C, D, W)
    assert set(eq) == {("Go", "Yield"), ("Yield", "Go")}


@pytest.mark.parametrize("C,D,W", VALID_TRIPLES)
def test_mixed_probability_bounds_and_indifference(C, D, W):
    p = equilibrium_go_probability(C, D, W)
    assert 0.0 < p < 1.0
    u_go = -p * C
    u_yield = -p * D - (1.0 - p) * W
    assert math.isclose(u_go, u_yield, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(u_go, expected_equilibrium_payoff(C, D, W), rel_tol=1e-12)

    probs = joint_action_probabilities(p)
    assert all(0.0 < v < 1.0 for v in probs.values())
    assert math.isclose(sum(probs.values()), 1.0, rel_tol=1e-12)


@pytest.mark.parametrize("C,D,W", VALID_TRIPLES)
def test_comparative_statics_signs_and_finite_differences(C, D, W):
    derivs = comparative_statics_derivatives(C, D, W)
    assert derivs["dp_dC"] < 0.0
    assert derivs["dp_dD"] > 0.0
    assert derivs["dp_dW"] > 0.0

    # Sign of du*/dC matches sign of (D - W)
    if W > D:
        assert derivs["du_dC"] < 0.0
    elif W < D:
        assert derivs["du_dC"] > 0.0
    else:
        assert math.isclose(derivs["du_dC"], 0.0, abs_tol=1e-12)

    h = 1e-6
    dp_dC_num = (equilibrium_go_probability(C + h, D, W) - equilibrium_go_probability(C - h, D, W)) / (2 * h)
    dp_dD_num = (equilibrium_go_probability(C, D + h, W) - equilibrium_go_probability(C, D - h, W)) / (2 * h)
    dp_dW_num = (equilibrium_go_probability(C, D, W + h) - equilibrium_go_probability(C, D, W - h)) / (2 * h)
    du_dC_num = (expected_equilibrium_payoff(C + h, D, W) - expected_equilibrium_payoff(C - h, D, W)) / (2 * h)

    assert math.isclose(derivs["dp_dC"], dp_dC_num, rel_tol=1e-5, abs_tol=1e-7)
    assert math.isclose(derivs["dp_dD"], dp_dD_num, rel_tol=1e-5, abs_tol=1e-7)
    assert math.isclose(derivs["dp_dW"], dp_dW_num, rel_tol=1e-5, abs_tol=1e-7)
    assert math.isclose(derivs["du_dC"], du_dC_num, rel_tol=1e-5, abs_tol=1e-7)


def test_invalid_parameters_raise():
    for bad in [(1.0, 1.0, 2.0), (0.5, 1.0, 2.0), (5.0, 0.0, 2.0), (5.0, 1.0, 0.0), (5.0, 1.0, -1.0)]:
        with pytest.raises(ValueError):
            validate_parameters(*bad)
