"""Optimizadores alternativos, con el presupuesto contado en evaluaciones.

`optimise` implementa Adam con diferencias finitas, que es lo que usa el articulo
auditado. Pero toda la parte del argumento que habla de **dinamica de
optimizacion** se ha contrastado con ese unico optimizador, un unico paso y una
unica inicializacion. Si el circuito tuviera un sesgo inductivo util que solo
aparece bien optimizado, no lo habriamos visto.

Aqui se anaden los que faltan y, sobre todo, se cambia la moneda del presupuesto.

**El presupuesto se cuenta en evaluaciones de la funcion de coste, no en pasos.**
Adam con diferencias centradas gasta `2n+1` evaluaciones por paso; SPSA gasta
dos, sea cual sea `n`; Nelder-Mead gasta una por punto probado. Comparar «cien
pasos» de uno contra «cien pasos» de otro le regala el experimento a SPSA por un
factor de `n`. Con `n = 9` los cien pasos de Adam del articulo son 1.901
evaluaciones, y esa es la cifra con la que hay que igualar.

Todos comparten la misma funcion de coste y devuelven el mismo
`OptimisationResult`, de modo que la unica diferencia entre brazos siga siendo la
lectura.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from vqaudit.optimise import (OptimisationResult, Readout, _finite_difference_gradient,
                              negative_sharpe)
from vqaudit.weights import expvals_to_weights


def initial_theta(n_params: int, scheme: str, seed: int) -> np.ndarray:
    """Las tres inicializaciones del barrido.

    `uniform` merece explicacion: con `theta_i = pi/2` el coseno del primer
    factor es cero, de modo que el producto acumulado se anula desde el principio
    y todos los `<Z_k>` valen cero. El mapa de pesos lleva eso exactamente a 1/N.
    Es un **arranque caliente en el benchmark**: la mejor oportunidad que se le
    puede dar al circuito, porque parte de la cartera que hay que batir.
    """
    rng = np.random.RandomState(seed)
    if scheme == "randn":
        return rng.randn(n_params)
    if scheme == "small":
        return 0.1 * rng.randn(n_params)
    if scheme == "uniform":
        return np.full(n_params, np.pi / 2.0) + 1e-3 * rng.randn(n_params)
    raise ValueError(f"inicializacion desconocida: {scheme}")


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
    """SPSA de Spall, con las secuencias estandar.

    Importa tenerlo porque es **el optimizador que se usa en hardware real**: dos
    evaluaciones por paso sea cual sea el numero de parametros, frente a las
    `2n+1` de las diferencias finitas. Si la ventaja del circuito dependiera de
    poder optimizarlo barato, aqui es donde aparecerlia.
    """
    rng = np.random.RandomState(seed + 9973)
    history = [cost(theta)]
    evals = 1
    n_steps = max(1, (budget_evals - 1) // 3)      # 2 del gradiente + 1 del registro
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
    """Optimiza con el metodo pedido, gastando `budget_evals` en total.

    Con `restarts > 1` el presupuesto se **reparte** entre los reinicios y se
    devuelve el mejor por **coste de entrenamiento**. Repartir y no multiplicar
    es lo que hace que la comparacion siga siendo a igualdad de computo; y elegir
    por coste de entrenamiento, y nunca por resultado fuera de muestra, es lo que
    la mantiene honesta.
    """
    cost: Callable[[np.ndarray], float] = (
        lambda t: negative_sharpe(expvals_to_weights(readout(t)), mu, cov))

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
            raise ValueError(f"optimizador desconocido: {optimiser}")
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
