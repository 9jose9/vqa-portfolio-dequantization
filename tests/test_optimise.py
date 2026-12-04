"""The optimiser, and the measure of how much work it really does."""
import numpy as np
import pytest

from vqaudit.ansatz import classical_tanh, paper_closed_form
from vqaudit.baselines import annual_moments, max_sharpe
from vqaudit.optimise import negative_sharpe, optimise
from vqaudit.weights import equal_weight_fraction, expvals_to_weights


def _problem(n_assets=8, seed=0):
    rng = np.random.default_rng(seed)
    factor = rng.normal(scale=0.01, size=(900, 1))
    rets = 0.5 * factor + rng.normal(scale=0.009, size=(900, n_assets))
    rets += np.linspace(-2e-4, 4e-4, n_assets)
    return rets, *annual_moments(rets, shrink=False)


def test_optimisation_reduces_the_cost():
    _, mu, cov = _problem()
    res = optimise(paper_closed_form, 8, mu, cov, budget=100)
    assert res.final_cost < res.initial_cost
    assert res.improvement > 0


def test_the_paper_budget_stops_short_of_the_classical_optimum():
    """With the audited study's budget the optimiser does not reach the optimum.

    It is not claimed that it barely moves: on a well-conditioned synthetic problem
    it recovers a good part of the way. What is true, and what matters, is that it
    stops earlier, and that the portfolio it delivers remains much closer to equal
    weight than the Markowitz solution.
    """
    rets, mu, cov = _problem()
    res = optimise(paper_closed_form, 8, mu, cov, budget=100, stepsize=0.01)

    optimum, _ = max_sharpe(rets, shrink=False)
    best = negative_sharpe(optimum, mu, cov)
    recovered = (res.initial_cost - res.final_cost) / (res.initial_cost - best)
    assert 0.0 < recovered < 1.0, f"recovered {recovered:.3f} of the gap to the optimum"
    assert equal_weight_fraction(res.weights) > equal_weight_fraction(optimum)


def test_the_map_can_reach_the_corners_in_principle():
    """The limitation is NOT one of expressivity.

    With c_i = cos(theta_i), the readout is z_k = c_1 ... c_k. Choosing
    c_j = 1 for j < k, c_k = c_{k+1} = -1 and c_j = 1 afterwards gives
    z_k = -1 and z_j = 1 elsewhere, that is, total concentration on asset k.
    The map reaches the vertices of the simplex; what it does not do is reach them
    by gradient descent from a random initialisation. The claim of the paper is
    about optimisation dynamics, not representability.
    """
    n, target = 6, 2
    cos_values = np.ones(n)
    cos_values[target] = -1.0
    cos_values[target + 1] = -1.0
    theta = np.arccos(cos_values)

    w = expvals_to_weights(paper_closed_form(theta))
    assert w[target] == pytest.approx(1.0, abs=1e-9)
    assert equal_weight_fraction(w) == pytest.approx(0.0, abs=1e-9)


def test_more_budget_gets_closer_to_the_classical_optimum():
    """The falsifiable prediction of this work.

    If the advantage of the VQA comes from under-optimisation, increasing the
    budget must bring it monotonically closer to the Markowitz optimum, which is
    precisely the concentrated solution it was said to differ from.
    """
    _, mu, cov = _problem()
    costs = [
        optimise(paper_closed_form, 8, mu, cov, budget=b).final_cost
        for b in (25, 100, 400, 1600)
    ]
    assert np.all(np.diff(costs) <= 1e-9), f"the cost should decrease: {costs}"
    assert costs[-1] < costs[0]


def test_more_budget_moves_away_from_equal_weight():
    """The other side: diversification disappears when optimising for real, which
    confirms that it was not a sought-after property but a starting point."""
    _, mu, cov = _problem()
    low = optimise(paper_closed_form, 8, mu, cov, budget=25)
    high = optimise(paper_closed_form, 8, mu, cov, budget=1600)
    assert equal_weight_fraction(high.weights) < equal_weight_fraction(low.weights)


def test_the_same_seed_gives_the_same_starting_point():
    """The original fixes the seed INSIDE the function, so every monthly
    rebalance starts from the same place. Hence the low turnover."""
    _, mu, cov = _problem()
    a = optimise(paper_closed_form, 8, mu, cov, budget=0, seed=42)
    b = optimise(paper_closed_form, 8, mu, cov, budget=0, seed=42)
    np.testing.assert_allclose(a.weights, b.weights)
    c = optimise(paper_closed_form, 8, mu, cov, budget=0, seed=43)
    assert not np.allclose(a.weights, c.weights)


def test_a_classical_readout_runs_through_the_same_loop():
    """The classical controls share optimiser, gradient and budget. If they did not,
    any difference would be one of method and not of map."""
    _, mu, cov = _problem()
    q = optimise(paper_closed_form, 8, mu, cov, budget=50)
    c = optimise(classical_tanh, 8, mu, cov, budget=50)
    assert q.n_evaluations == c.n_evaluations
    assert c.final_cost < c.initial_cost


def test_zero_budget_returns_the_initialisation():
    _, mu, cov = _problem()
    res = optimise(paper_closed_form, 8, mu, cov, budget=0)
    assert len(res.cost_history) == 1
    theta0 = np.random.RandomState(42).randn(8)
    np.testing.assert_allclose(res.weights, expvals_to_weights(paper_closed_form(theta0)))
