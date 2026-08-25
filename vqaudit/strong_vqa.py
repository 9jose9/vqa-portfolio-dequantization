"""La mejor version defendible del VQA, pre-especificada.

Un revisor razonable preguntara si la construccion falla porque esta mal
configurada. Este modulo responde: se corrigen las cuatro debilidades que el
propio analisis identifico, cada una por una razon declarada de antemano y
ninguna elegida por mejorar el resultado.

1. **Invariancia al orden.** La cadena de entrelazamiento no es simetrica bajo
   permutacion de cables, de modo que la cartera depende del orden en que se
   listen los activos --31 puntos de retorno anual de rango medidos--. Se corrige
   promediando sobre `n_orders` ordenes aleatorios dentro de la propia
   estrategia. Deja de haber una eleccion arbitraria escondida.

2. **Presupuesto suficiente.** El barrido muestra que el coste satura hacia los
   400 pasos, no en los 100 habituales. Se usa 400.

3. **Estimador de covarianza igualado.** La construccion estandar da Ledoit-Wolf
   al brazo clasico y covarianza muestral cruda al cuantico. Es un confundido
   que perjudica al cuantico, asi que se le da tambien Ledoit-Wolf.

4. **Reinicios multiples.** Varios puntos de partida por orden, quedandose con
   el de menor coste **de entrenamiento**. Es optimizacion legitima: no mira el
   periodo de evaluacion. Seleccionar por resultado fuera de muestra seria
   justamente el error que este trabajo denuncia.

Lo que este modulo NO hace es barrer configuraciones buscando una que gane. Es
una sola estrategia, fijada antes de correrla, contrastada contra un umbral
declarado antes de mirar.
"""
from __future__ import annotations

import numpy as np

from vqaudit.baselines import annual_moments
from vqaudit.fast import optimise_fast

BUDGET = 400
N_ORDERS = 8
N_RESTARTS = 2


def _best_of_restarts(mu, cov, n_assets, budget, seeds):
    """Mejor de varios reinicios, elegido por coste DE ENTRENAMIENTO.

    Se usa `optimise_fast`, que `tests/test_fast.py` verifica identica a la
    version escalar hasta 1e-10. Es la misma optimizacion, evaluada en lote.
    """
    best_weights, best_cost = None, np.inf
    for seed in seeds:
        weights, cost = optimise_fast(n_assets, mu, cov, budget=budget, seed=seed)
        if cost < best_cost:
            best_cost, best_weights = cost, weights
    return best_weights


def strong_vqa_strategy(
    budget: int = BUDGET,
    n_orders: int = N_ORDERS,
    n_restarts: int = N_RESTARTS,
    shrink: bool = True,
    seed: int = 0,
):
    """Estrategia de backtest con las cuatro correcciones aplicadas."""
    rng = np.random.default_rng(seed)

    def strategy(window):
        n = window.shape[1]
        rets = window.pct_change().dropna()
        if len(rets) < 30:
            return np.ones(n) / n, True

        mu_all, cov_all = annual_moments(rets.to_numpy(), shrink=shrink)

        accumulated = np.zeros(n)
        for _ in range(n_orders):
            order = rng.permutation(n)
            inverse = np.argsort(order)

            mu = mu_all[order]
            cov = cov_all[np.ix_(order, order)]
            seeds = [int(rng.integers(1_000_000)) for _ in range(n_restarts)]

            weights = _best_of_restarts(mu, cov, n, budget, seeds)
            accumulated += weights[inverse]

        weights = accumulated / n_orders
        return weights / weights.sum(), False

    return strategy


def order_invariance_error(strategy, window, n_trials: int = 6, seed: int = 0) -> float:
    """Cuanto cambia la cartera al relistar los activos.

    Con la estrategia estandar esto es grande; con la fuerte deberia caer a la
    escala del ruido de Monte Carlo del promedio sobre ordenes. Es la
    comprobacion de que la correccion 1 hace lo que dice.
    """
    rng = np.random.default_rng(seed)
    columns = list(window.columns)
    portfolios = []
    for _ in range(n_trials):
        order = list(rng.permutation(columns))
        weights, _ = strategy(window[order])
        back = {asset: w for asset, w in zip(order, weights)}
        portfolios.append(np.array([back[c] for c in columns]))
    portfolios = np.array(portfolios)
    return float(np.abs(portfolios - portfolios.mean(axis=0)).sum(axis=1).mean())
