"""The backtest strategies, with the same signature as the benchmarks.

A strategy receives the price window and returns `(weights, fallback)`. The VQA
arm is built with `vqa_strategy`, which exposes as parameters precisely the
design decisions that the audited study leaves fixed and unjustified: the
readout, the optimisation budget, the step size, the seed and whether the
covariance carries shrinkage.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from vqaudit.ansatz import layered_expvals, paper_closed_form
from vqaudit.baselines import BASELINES, annual_moments
from vqaudit.optimise import optimise


def vqa_strategy(
    readout: Callable[[np.ndarray], np.ndarray] | None = None,
    n_params: int | None = None,
    budget: int = 100,
    stepsize: float = 0.01,
    seed: int = 42,
    shrink: bool = False,
):
    """VQA arm. By default it reproduces the paper: closed form of the one-layer
    ansatz, 100 Adam steps at 0.01, seed 42 and covariance WITHOUT shrinkage.
    """
    def strategy(window):
        rets = window.pct_change().dropna()
        n = window.shape[1]
        if len(rets) < 30:
            return np.ones(n) / n, True
        mu, cov = annual_moments(rets.to_numpy(), shrink=shrink)
        fn = readout if readout is not None else paper_closed_form
        p = n_params if n_params is not None else n
        return optimise(fn, p, mu, cov, budget=budget, stepsize=stepsize, seed=seed).weights, False

    return strategy


def fast_layered_vqa_strategy(n_layers: int, entangler: str = "chain",
                              budget: int = 100, seed: int = 42, shrink: bool = False):
    """Same as `layered_vqa_strategy` but evaluating the circuit in batch.

    It gives the same result --`tests/test_fast.py` checks it against one-by-one
    evaluation-- and is about fifteen times faster, which is what makes it
    feasible to sweep ansatze over twenty-one years instead of six.
    """
    from vqaudit.fast import circuit_batch, optimise_fast

    def strategy(window):
        n = window.shape[1]
        rets = window.pct_change().dropna()
        if len(rets) < 30:
            return np.ones(n) / n, True
        mu, cov = annual_moments(rets.to_numpy(), shrink=shrink)
        weights, _ = optimise_fast(n * n_layers, mu, cov, budget=budget, seed=seed,
                                   readout=circuit_batch(n, n_layers, entangler))
        return weights, False

    return strategy


def layered_vqa_strategy(n_layers: int, entangler: str = "chain", **kw):
    """VQA arm with a layered ansatz, genuinely simulating the circuit.

    It exists to answer the predictable objection: the closed form holds for the
    one-layer ansatz, but a deeper one escapes it. Here one can check whether
    escaping helps at all.
    """
    def strategy(window):
        n = window.shape[1]
        def readout(t):
            return layered_expvals(t, n, n_layers, entangler)
        return vqa_strategy(readout=readout, n_params=n * n_layers, **kw)(window)

    return strategy


def baseline_strategy(name: str, shrink: bool = True):
    fn = BASELINES[name]

    def strategy(window):
        rets = window.pct_change().dropna()
        if len(rets) < 30:
            n = window.shape[1]
            return np.ones(n) / n, True
        return fn(rets.to_numpy(), shrink=shrink)

    return strategy
