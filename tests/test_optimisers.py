"""The alternative optimisers, and above all that the budget is fair."""
import numpy as np
import pytest

from vqaudit.ansatz import classical_cosine, paper_closed_form
from vqaudit.optimise import optimise
from vqaudit.optimisers import initial_theta, optimise_with
from vqaudit.weights import expvals_to_weights


def _problem(n=9, seed=0):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.08, 0.04, n)
    a = rng.normal(size=(n, n))
    cov = (a @ a.T) / n * 0.04 + np.eye(n) * 0.01
    return mu, cov


def test_uniform_init_starts_at_equal_weight_within_tolerance():
    """The `uniform` initialisation is a warm start at the benchmark.

    With theta = pi/2 the first cosine is zero, the cumulative product vanishes and
    all the <Z_k> are zero, which the map takes to 1/N. The code adds a normal
    perturbation of standard deviation 0.001 to the angles, so the start is
    close to 1/N and not equal to it; if it
    were far, the arm would not be starting from where it claims to start.
    """
    n = 9
    theta = initial_theta(n, "uniform", seed=0)
    w = expvals_to_weights(paper_closed_form(theta))
    np.testing.assert_allclose(w, np.ones(n) / n, atol=1e-3)


def test_every_optimiser_respects_its_evaluation_budget():
    """What makes the comparison fair. If one spent more evaluations than another,
    the difference between arms would be one of budget and not of map."""
    mu, cov = _problem()
    for opt in ("adam", "spsa", "nelder_mead"):
        out = optimise_with(paper_closed_form, 9, mu, cov, optimiser=opt,
                            budget_evals=600, stepsize=0.05)
        assert out.n_evaluations <= 660, f"{opt} spent {out.n_evaluations}"


def test_adam_at_the_paper_budget_reproduces_the_original_loop():
    """The default arm must remain the one in the audited study.

    A hundred steps with n = 9 are 1 + 100*(2*9+1) = 1901 evaluations. With that
    budget `optimise_with` must coincide with `optimise`.
    """
    mu, cov = _problem()
    a = optimise(paper_closed_form, 9, mu, cov, budget=100, stepsize=0.01, seed=42)
    b = optimise_with(paper_closed_form, 9, mu, cov, optimiser="adam",
                      budget_evals=1901, stepsize=0.01, init="randn", seed=42)
    np.testing.assert_allclose(a.weights, b.weights, atol=1e-10)


def test_more_budget_never_worsens_the_training_cost():
    """Within one optimiser, more budget cannot worsen the fit IN TRAINING. If it
    did, the loop would be wrong."""
    mu, cov = _problem()
    costs = [
        optimise_with(paper_closed_form, 9, mu, cov, optimiser="adam",
                      budget_evals=b, stepsize=0.01).cost_history.min()
        for b in (400, 2000, 8000)
    ]
    assert costs[1] <= costs[0] + 1e-9
    assert costs[2] <= costs[1] + 1e-9


def test_restarts_split_the_budget_instead_of_multiplying_it():
    """With restarts the total spend must not grow: it is split. Multiplying it
    would be giving more compute to the arm that uses them."""
    mu, cov = _problem()
    one = optimise_with(paper_closed_form, 9, mu, cov, budget_evals=4000, restarts=1)
    eight = optimise_with(paper_closed_form, 9, mu, cov, budget_evals=4000, restarts=8)
    assert eight.n_evaluations <= one.n_evaluations * 1.1


def test_restarts_at_equal_depth_never_worsen_the_training_cost():
    """At equal depth per restart, restarting can only help: the best of several is
    chosen. This is the property that justifies the option."""
    mu, cov = _problem(seed=3)
    one = optimise_with(paper_closed_form, 9, mu, cov, budget_evals=2000,
                        restarts=1, init="randn", seed=7)
    eight = optimise_with(paper_closed_form, 9, mu, cov, budget_evals=16000,
                         restarts=8, init="randn", seed=7)   # 2000 per restart
    assert eight.cost_history.min() <= one.cost_history.min() + 1e-9


def test_splitting_a_fixed_budget_across_restarts_can_make_it_worse():
    """And at a fixed TOTAL budget, restarting trades depth for breadth, which
    can be costly.

    This is worth stating: restarts are not free, and a version of the experiment
    that granted them to the circuit without deducting them from the compute
    would be comparing at different budgets. Here eight restarts of a thousand
    evaluations lose against a single run of eight thousand.
    """
    mu, cov = _problem(seed=3)
    one = optimise_with(paper_closed_form, 9, mu, cov, budget_evals=8000,
                        restarts=1, init="randn", seed=7)
    eight = optimise_with(paper_closed_form, 9, mu, cov, budget_evals=8000,
                         restarts=8, init="randn", seed=7)
    assert eight.cost_history.min() > one.cost_history.min()


def test_the_control_gets_exactly_the_same_treatment():
    """The whole point of the experiment: any adjustment the circuit receives is
    received by its control. If the signature did not allow it, the comparison would
    be biased by construction."""
    mu, cov = _problem()
    kw = dict(optimiser="spsa", budget_evals=2000, stepsize=0.1,
              init="small", restarts=4, seed=1)
    circuit = optimise_with(paper_closed_form, 9, mu, cov, **kw)
    control = optimise_with(classical_cosine, 9, mu, cov, **kw)
    assert circuit.n_evaluations == control.n_evaluations


@pytest.mark.parametrize("scheme", ["randn", "small", "uniform"])
def test_initialisations_are_reproducible_and_distinct(scheme):
    a = initial_theta(9, scheme, seed=5)
    b = initial_theta(9, scheme, seed=5)
    np.testing.assert_allclose(a, b)
    other = initial_theta(9, scheme, seed=6)
    assert not np.allclose(a, other)


def test_an_unknown_optimiser_fails_loudly():
    mu, cov = _problem()
    with pytest.raises(ValueError):
        optimise_with(paper_closed_form, 9, mu, cov, optimiser="magia")
