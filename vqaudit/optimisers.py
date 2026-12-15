"""Alternative optimisers, with the budget counted in evaluations.

`optimise` implements Adam with finite differences, which is what the audited
paper uses. But the whole part of the argument that concerns **optimisation
dynamics** has been tested with that single optimiser, a single step size and a
single initialisation. Had the circuit a useful inductive bias that appears only
when well optimised, we would not have seen it.

Here the missing ones are added and, above all, the currency of the budget is
changed.

**The budget is counted in evaluations of the cost function, not in steps.**
Adam with central differences spends `2n+1` evaluations per step; SPSA spends
two, whatever `n`; Nelder-Mead spends one per point tried. Comparing "a hundred
steps" of one against "a hundred steps" of another hands the experiment to SPSA
by a factor of `n`. With `n = 9` the paper's hundred Adam steps are 1,901
evaluations, and that is the figure to match.

All share the same cost function and return the same `OptimisationResult`, so
that the only difference between arms remains the readout.
"""
from __future__ import annotations


import numpy as np

from vqaudit.optimise import (OptimisationResult, Readout, _finite_difference_gradient,
                              negative_sharpe)
from vqaudit.weights import expvals_to_weights


def initial_theta(n_params: int, scheme: str, seed: int) -> np.ndarray:
    """The three initialisations of the sweep.

    `uniform` deserves an explanation: with `theta_i = pi/2` the cosine of the
    first factor is zero, so the cumulative product vanishes from the start
    and all the `<Z_k>` are zero. The weight map takes that exactly to 1/N.
    It is a **warm start at the benchmark**: the best chance one can give the
    circuit, because it starts from the portfolio that has to be beaten.

    The angles are not set to `pi/2` exactly: a perturbation of standard
    deviation 0.001 is added, because at `pi/2` the gradient with respect to
    every angle but the first is zero. The starting portfolio is therefore
    within about 0.001 of 1/N and not equal to it, although the analysis plan
    says "exactly".
    """
    rng = np.random.RandomState(seed)
    if scheme == "randn":
        return rng.randn(n_params)
    if scheme == "small":
        return 0.1 * rng.randn(n_params)
    if scheme == "uniform":
        return np.full(n_params, np.pi / 2.0) + 1e-3 * rng.randn(n_params)
    raise ValueError(f"unknown initialisation: {scheme}")


def _adam(cost, theta, budget_evals, stepsize, n_params,
          beta1=0.9, beta2=0.999, eps=1e-8):
    m, v = np.zeros(n_params), np.zeros(n_params)
    history = [cost(theta)]
    evals = 1
    per_step = 2 * n_params + 1
    step = 0
    while evals + per_step <= budget_evals:
        step += 1
        grad = _finite_difference_gradient(cost, theta)
        evals += 2 * n_params
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad * grad
        theta = theta - stepsize * (m / (1 - beta1**step)) / (
            np.sqrt(v / (1 - beta2**step)) + eps)
        history.append(cost(theta))
        evals += 1
    return theta, history, evals


def _spsa(cost, theta, budget_evals, stepsize, n_params, seed,
          alpha=0.602, gamma=0.101, c=0.1, A_frac=0.1):
    """Spall's SPSA, with the standard sequences.

    It matters to have it because it is **the optimiser used on real hardware**:
    two evaluations per step whatever the number of parameters, against the
    `2n+1` of finite differences. If the circuit's advantage depended on being
    cheap to optimise, this is where it would appear.
    """
    rng = np.random.RandomState(seed + 9973)
    history = [cost(theta)]
    evals = 1
    n_steps = max(1, (budget_evals - 1) // 3)      # 2 for the gradient + 1 for the log
    A = max(1.0, A_frac * n_steps)
    for k in range(1, n_steps + 1):
        ak = stepsize / (k + A) ** alpha
        ck = c / k ** gamma
        delta = rng.choice([-1.0, 1.0], size=n_params)
        plus, minus = cost(theta + ck * delta), cost(theta - ck * delta)
        evals += 2
        theta = theta - ak * (plus - minus) / (2.0 * ck) * delta
        history.append(cost(theta))
        evals += 1
    return theta, history, evals


def _nelder_mead(cost, theta, budget_evals):
    from scipy.optimize import minimize

    history = []

    def tracked(t):
        value = cost(t)
        history.append(value)
        return value

    out = minimize(tracked, theta, method="Nelder-Mead",
                   options={"maxfev": budget_evals, "fatol": 1e-12, "xatol": 1e-12})
    return out.x, (history or [cost(theta)]), len(history)


def optimise_with(
    readout: Readout,
    n_params: int,
    mu: np.ndarray,
    cov: np.ndarray,
    optimiser: str = "adam",
    budget_evals: int = 1901,
    stepsize: float = 0.01,
    init: str = "randn",
    restarts: int = 1,
    seed: int = 42,
) -> OptimisationResult:
    """Optimise with the requested method, spending `budget_evals` in total.

    With `restarts > 1` the budget is **split** among the restarts and the best
    one by **training cost** is returned. Splitting rather than multiplying is
    what keeps the comparison at equal compute; and choosing by training cost,
    never by out-of-sample result, is what keeps it honest.
    """
    def cost(t: np.ndarray) -> float:
        return (negative_sharpe(expvals_to_weights(readout(t)), mu, cov))

    per_restart = max(3, budget_evals // max(1, restarts))
    best = None
    for r in range(restarts):
        theta0 = initial_theta(n_params, init, seed + 1000 * r)
        if optimiser == "adam":
            theta, history, evals = _adam(cost, theta0, per_restart, stepsize, n_params)
        elif optimiser == "spsa":
            theta, history, evals = _spsa(cost, theta0, per_restart, stepsize,
                                          n_params, seed + 1000 * r)
        elif optimiser == "nelder_mead":
            theta, history, evals = _nelder_mead(cost, theta0, per_restart)
        else:
            raise ValueError(f"unknown optimiser: {optimiser}")
        final = float(np.min(history))
        if best is None or final < best[0]:
            best = (final, theta, history, evals)

    _, theta, history, evals = best
    return OptimisationResult(
        weights=expvals_to_weights(readout(theta)),
        theta=theta,
        cost_history=np.array(history),
        n_evaluations=evals * restarts,
    )
