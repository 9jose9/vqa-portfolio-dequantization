"""The optimisation loop, identical for all arms.

All that distinguishes one arm from another is the readout function `readout`,
which maps parameters to expectation values. The optimiser, the gradient
estimator, the number of steps, the step size and the seed are the same. It is
the only way for a difference between arms to be attributable to the map and
not to the compute budget.

**The budget is a variable of the experiment, not a constant.** The audited
paper uses exactly 100 Adam steps with step size 0.01 from a `randn`
initialisation, and fixes the seed INSIDE the function, so each monthly
rebalancing starts from the same point. If the advantage it reports comes
from under-optimisation, increasing the budget should destroy it
monotonically: the policy converges towards the Markowitz optimum and inherits
its overfitting. That prediction is falsifiable and is tested in `scripts/`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from vqaudit.weights import expvals_to_weights

Readout = Callable[[np.ndarray], np.ndarray]


def negative_sharpe(weights: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> float:
    ret = float(weights @ mu)
    vol = float(np.sqrt(max(weights @ cov @ weights, 0.0)))
    return -ret / (vol + 1e-9)


@dataclass(frozen=True)
class OptimisationResult:
    weights: np.ndarray
    theta: np.ndarray
    cost_history: np.ndarray
    n_evaluations: int

    @property
    def initial_cost(self) -> float:
        return float(self.cost_history[0])

    @property
    def final_cost(self) -> float:
        return float(self.cost_history[-1])

    @property
    def improvement(self) -> float:
        """How far the cost has dropped since initialisation.

        It is the direct measure of how much work the optimiser has actually
        done, and hence of whether the resulting portfolio is a solution or a
        starting point.
        """
        return self.initial_cost - self.final_cost


def _finite_difference_gradient(fn, theta, h=1e-6):
    """Central-difference gradient, common to all arms.

    It is preferred over the parameter-shift rule precisely because the latter
    exists only for the quantum arm: using it there and finite differences on
    the controls would introduce a difference of method where the experiment
    requires there to be none.
    """
    g = np.zeros_like(theta)
    for i in range(len(theta)):
        step = np.zeros_like(theta)
        step[i] = h
        g[i] = (fn(theta + step) - fn(theta - step)) / (2.0 * h)
    return g


def optimise(
    readout: Readout,
    n_params: int,
    mu: np.ndarray,
    cov: np.ndarray,
    budget: int = 100,
    stepsize: float = 0.01,
    seed: int = 42,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> OptimisationResult:
    """Adam on the negative-Sharpe cost, replicating the original.

    `np.random.RandomState(seed).randn` is used so that the initialisation
    matches that of `qml.numpy.random.seed(seed); qml.numpy.random.randn`,
    which is what the audited notebook does.
    """
    def cost(t):
        return negative_sharpe(expvals_to_weights(readout(t)), mu, cov)

    theta = np.random.RandomState(seed).randn(n_params)
    m = np.zeros(n_params)
    v = np.zeros(n_params)
    history = [cost(theta)]
    evaluations = 1

    for step in range(1, budget + 1):
        grad = _finite_difference_gradient(cost, theta)
        evaluations += 2 * n_params
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad * grad
        theta = theta - stepsize * (m / (1 - beta1**step)) / (
            np.sqrt(v / (1 - beta2**step)) + eps
        )
        history.append(cost(theta))
        evaluations += 1

    return OptimisationResult(
        weights=expvals_to_weights(readout(theta)),
        theta=theta,
        cost_history=np.array(history),
        n_evaluations=evaluations,
    )
