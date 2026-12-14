"""The reachable set: that the closed characterisation is the correct one."""
import numpy as np
import pytest

from vqaudit.ansatz import paper_closed_form
from vqaudit.reach import (are_reachable, feasible_interval, is_reachable,
                           is_reachable_bruteforce, reachable_fraction,
                           wilson_interval)
from vqaudit.weights import expvals_to_weights


def test_the_magnitude_of_the_cumulative_product_does_not_grow():
    """The premise of the whole argument."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        z = paper_closed_form(rng.normal(size=12))
        assert np.all(np.diff(np.abs(z)) <= 1e-12)


def test_what_the_circuit_produces_is_reachable():
    """Necessary condition: the criterion cannot reject its own output."""
    rng = np.random.default_rng(1)
    for _ in range(300):
        w = expvals_to_weights(paper_closed_form(rng.normal(size=9)))
        assert is_reachable(w)


def test_the_vertices_are_reachable():
    """The audited study states that the map reaches the vertices. It does."""
    for n in (5, 9, 15):
        for k in (0, n - 1):
            w = np.zeros(n)
            w[k] = 1.0
            assert is_reachable(w)


def test_the_equal_weight_portfolio_is_reachable():
    for n in (4, 9, 32):
        assert is_reachable(np.ones(n) / n)


@pytest.mark.parametrize("n", [3, 4, 5, 6, 9])
def test_closed_form_criterion_matches_grid_search(n):
    """The two routes agree DRAW BY DRAW, not just in aggregate.

    This is the strong contrast: a sign error in the algebra would not survive
    it. Comparing only the fractions would let compensating errors through.
    """
    rng = np.random.default_rng(7)
    for w in rng.dirichlet(np.ones(n), size=120):
        assert is_reachable(w) == is_reachable_bruteforce(w, n_grid=40_000)


def test_the_reachable_fraction_collapses_with_n():
    """The result in the manuscript's table."""
    assert reachable_fraction(3, n_draws=40_000, seed=3)[0] > 0.45
    assert reachable_fraction(6, n_draws=40_000, seed=3)[0] < 0.05
    assert reachable_fraction(12, n_draws=40_000, seed=3)[0] < 1e-3


def test_vectorised_version_matches_the_scalar_one():
    """`are_reachable` is what produces the table; it must give the same as the
    scalar route, which is the one checked against the grid search."""
    rng = np.random.default_rng(123)
    for n in (3, 4, 7, 9, 15):
        w = rng.dirichlet(np.ones(n), size=2000)
        expected = np.array([is_reachable(x) for x in w])
        assert (are_reachable(w) == expected).all()


def test_wilson_does_not_claim_impossibility_with_zero_hits():
    lo, hi = wilson_interval(0, 2_000_000)
    assert lo == 0.0
    assert 0 < hi < 1e-5


def test_an_explicit_unreachable_portfolio_exists():
    """A hand-made counterexample, so that the result does not depend on sampling.

    The two tiny weights in the centre require c >= 103, and the first pair
    requires c <= 1.34. The half-lines do not intersect.
    """
    w = np.array([0.2993, 0.4488, 0.0087, 0.0010, 0.2422])
    lo, hi = feasible_interval(w)
    assert lo > hi
    assert not is_reachable(w)
    assert not is_reachable_bruteforce(w)


def test_the_feasible_interval_can_degenerate_to_a_point():
    """Knife-edge cases exist, which is why the tolerance is fixed."""
    rng = np.random.default_rng(11)
    widths = [np.subtract(*reversed(feasible_interval(rng.dirichlet(np.ones(5)))))
              for _ in range(4000)]
    widths = [a for a in widths if a >= 0]
    assert min(widths) < 5e-3


def test_the_cap_on_the_interval_matters():
    """The half-lines can intersect OUTSIDE the admissible interval.

    Example: for w = (0.6, 0.3, 0.1) the two half-lines are c >= 10/9 and
    c >= 5/2 and they intersect, but c cannot exceed 1/max(w) = 5/3. The
    portfolio is not reachable, and the criterion says so only if it applies
    the cap.
    """
    w = np.array([0.6, 0.3, 0.1])
    lo, hi = feasible_interval(w)
    assert lo == pytest.approx(2.5)
    assert hi == pytest.approx(5.0 / 3.0)
    assert not is_reachable(w)
    assert not is_reachable_bruteforce(w)


@pytest.mark.parametrize("n", [3, 5, 9, 15, 32])
def test_a_portfolio_sorted_from_smallest_to_largest_is_always_reachable(n):
    """With non-decreasing weights every constraint is an upper bound on c.

    This gives the 1/n! bound on the reachable fraction for a fixed order, and
    that the union over the n! orders covers the simplex.
    """
    rng = np.random.default_rng(n)
    w = np.sort(rng.dirichlet(np.ones(n), size=2000), axis=1)
    assert are_reachable(w).all()
    lo, hi = feasible_interval(w[0])
    assert lo == 0.0 and hi > 0.0


def test_the_estimated_fraction_respects_the_factorial_bound():
    """The manuscript's table cannot fall below 1/n!."""
    from math import factorial
    for n in (3, 4, 5, 6):
        frac, _, hi = reachable_fraction(n, n_draws=200_000, seed=1)
        assert hi >= 1.0 / factorial(n)
        assert frac >= 1.0 / factorial(n)
