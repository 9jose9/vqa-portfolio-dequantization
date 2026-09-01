"""Las estrategias del backtest, con la misma firma que los benchmarks.

Una estrategia recibe la ventana de precios y devuelve `(pesos, fallback)`. El
brazo VQA se construye con `vqa_strategy`, que expone como parametros
justamente las decisiones de diseno que el articulo auditado deja fijas y sin
justificar: la lectura, el presupuesto de optimizacion, el paso, la semilla y si
la covarianza lleva shrinkage.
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
    """Brazo VQA. Por defecto reproduce el articulo: forma cerrada del ansatz de
    una capa, 100 pasos de Adam a 0.01, semilla 42 y covarianza SIN shrinkage.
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
    """Igual que `layered_vqa_strategy` pero evaluando el circuito en lote.

    Da el mismo resultado --`tests/test_fast.py` lo comprueba contra la
    evaluacion una a una-- y es unas quince veces mas rapido, que es lo que hace
    viable barrer ansatze sobre veintiun anos en lugar de sobre seis.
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
    """Brazo VQA con ansatz por capas, simulando el circuito de verdad.

    Existe para responder la objecion previsible: la forma cerrada vale para el
    ansatz de una capa, pero uno mas profundo escapa de ella. Aqui se puede
    comprobar si escapar sirve de algo.
    """
    def strategy(window):
        n = window.shape[1]
        readout = lambda t: layered_expvals(t, n, n_layers, entangler)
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
