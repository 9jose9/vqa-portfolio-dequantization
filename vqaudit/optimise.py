"""El bucle de optimizacion, identico para todos los brazos.

Todo lo que distingue a un brazo de otro es la funcion de lectura `readout`,
que va de parametros a valores esperados. El optimizador, el estimador del
gradiente, el numero de pasos, el paso y la semilla son los mismos. Es la unica
forma de que una diferencia entre brazos sea atribuible al mapa y no al
presupuesto de computo.

**El presupuesto es una variable del experimento, no una constante.** El
articulo auditado usa exactamente 100 pasos de Adam con paso 0.01 desde una
inicializacion `randn`, y fija la semilla DENTRO de la funcion, de modo que
cada rebalanceo mensual arranca del mismo punto. Si la ventaja que reporta
proviene de infra-optimizacion, aumentar el presupuesto debe destruirla de
forma monotona: la politica converge hacia el optimo de Markowitz y hereda su
sobreajuste. Esa prediccion es falsable y se contrasta en `scripts/`.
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
        """Cuanto ha bajado el coste desde la inicializacion.

        Es la medida directa de cuanto trabajo ha hecho realmente el
        optimizador, y por tanto de si la cartera resultante es una solucion o
        un punto de partida.
        """
        return self.initial_cost - self.final_cost


def _finite_difference_gradient(fn, theta, h=1e-6):
    """Gradiente por diferencias centradas, comun a todos los brazos.

    Se prefiere a la regla de desplazamiento de parametros precisamente porque
    esta ultima solo existe para el brazo cuantico: usarla alli y diferencias
    finitas en los controles introduciria una diferencia de metodo donde el
    experimento exige que no la haya.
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
    """Adam sobre el coste de Sharpe negativo, replicando el original.

    Se usa `np.random.RandomState(seed).randn` para que la inicializacion
    coincida con la de `qml.numpy.random.seed(seed); qml.numpy.random.randn`,
    que es lo que hace el cuaderno auditado.
    """
    cost = lambda t: negative_sharpe(expvals_to_weights(readout(t)), mu, cov)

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
