"""El mejor Sharpe que la lectura puede representar, calculado sin pasar por el
optimizador del circuito.

`scripts/run_reachability.py` compara el coste que alcanza el circuito con el
optimo del control. Eso no dice cuanto de la brecha se debe a que el optimo no es
representable y cuanto a que la busqueda no encontro la mejor cartera que si lo
es. Para separarlo hace falta el minimo del coste sobre el conjunto alcanzable,
obtenido por una via que no dependa de entrenar el circuito.

El conjunto alcanzable (seccion 3.3 del articulo) es

    z = s * m,   s en {-1,+1}^n,   1 >= m_1 >= ... >= m_n >= 0,
    w proporcional a u = (1 - z) / 2.

Fijado el patron de signos `s`, `u` recorre un politopo. El Sharpe es invariante
de escala, asi que maximizarlo sobre ese politopo equivale a

    minimizar  y' Sigma y
    sujeto a   mu' y = 1,
               y = (tau - s*q) / 2,   tau >= q_1 >= ... >= q_n >= 0,

que es un programa cuadratico convexo (la homogeneizacion habitual del problema
de maximo Sharpe). Su optimo es global, y el Sharpe maximo de la pieza es
`1/sqrt(valor)`. Si es infactible, la pieza no contiene ninguna cartera de
retorno esperado positivo. Enumerando los `2^n` patrones se obtiene el optimo
global sobre el conjunto alcanzable, salvo la tolerancia del solver.

Solo es viable para `n` pequeno: nueve activos son 512 programas; treinta y dos
serian 2^32.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

SOLVER_TOL = 1e-9


@dataclass
class OptimoCertificado:
    coste: float            # -Sharpe, en las mismas unidades que `negative_sharpe`
    pesos: np.ndarray
    patron: tuple | None    # signos del patron ganador; None para el simplex
    piezas_factibles: int
    theta: np.ndarray | None = None


def _chol(cov: np.ndarray) -> np.ndarray:
    cov = np.asarray(cov, dtype=float)
    return np.linalg.cholesky(cov + 1e-12 * np.eye(len(cov)))


def optimo_simplex(mu: np.ndarray, cov: np.ndarray, solver: str = "CLARABEL") -> OptimoCertificado:
    """Maximo Sharpe sobre todo el simplex, como programa convexo."""
    import cvxpy as cp

    mu = np.asarray(mu, dtype=float)
    n = len(mu)
    if mu.max() <= 0:
        raise ValueError("ningun activo tiene retorno esperado positivo")
    lt = _chol(cov).T
    y = cp.Variable(n)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(lt @ y)), [mu @ y == 1, y >= 0])
    prob.solve(solver=solver)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"el solver devolvio {prob.status}")
    yv = np.clip(np.asarray(y.value, dtype=float), 0.0, None)
    w = yv / yv.sum()
    return OptimoCertificado(coste=_coste(w, mu, cov), pesos=w, patron=None, piezas_factibles=1)


def _coste(w: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> float:
    from vqaudit.optimise import negative_sharpe

    return float(negative_sharpe(w, mu, cov))


def angulos_de(z: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Construccion inversa de la seccion 3.3: angulos que dan la lectura `z`."""
    z = np.asarray(z, dtype=float)
    cosenos = np.empty_like(z)
    cosenos[0] = z[0]
    for k in range(1, len(z)):
        cosenos[k] = z[k] / z[k - 1] if abs(z[k - 1]) > eps else 0.0
    return np.arccos(np.clip(cosenos, -1.0, 1.0))


def optimo_alcanzable(mu: np.ndarray, cov: np.ndarray, solver: str = "CLARABEL") -> OptimoCertificado:
    """Minimo del coste sobre el conjunto alcanzable, para el orden dado.

    Enumera los `2^n` patrones de signo y resuelve un programa convexo en cada
    uno. Devuelve ademas los angulos que realizan el optimo, de modo que el valor
    queda acotado por los dos lados: por abajo por la enumeracion, y por arriba
    porque el circuito evaluado en esos angulos lo alcanza.
    """
    import cvxpy as cp

    mu = np.asarray(mu, dtype=float)
    n = len(mu)
    if n > 16:
        raise ValueError("la enumeracion de patrones solo es viable para n <= 16")
    if mu.max() <= 0:
        raise ValueError("ningun activo tiene retorno esperado positivo")
    lt = _chol(cov).T

    s = cp.Parameter(n)
    tau = cp.Variable()
    q = cp.Variable(n)
    y = (tau - cp.multiply(s, q)) / 2
    restricciones = [mu @ y == 1, q[0] <= tau, q[:-1] >= q[1:], q >= 0]
    prob = cp.Problem(cp.Minimize(cp.sum_squares(lt @ y)), restricciones)

    mejor_valor, mejor = np.inf, None
    factibles = 0
    for patron in itertools.product((1.0, -1.0), repeat=n):
        s.value = np.array(patron)
        try:
            prob.solve(solver=solver, warm_start=True)
        except cp.error.SolverError:
            continue
        if prob.status not in ("optimal", "optimal_inaccurate"):
            continue
        factibles += 1
        if prob.value < mejor_valor:
            mejor_valor = float(prob.value)
            mejor = (patron, float(tau.value), np.asarray(q.value, dtype=float).copy())

    if mejor is None:
        raise RuntimeError("ninguna pieza factible")
    patron, tau_v, q_v = mejor
    # Se proyecta a la region factible antes de reconstruir, porque el solver
    # deja violaciones del orden de su tolerancia.
    q_v = np.clip(q_v, 0.0, tau_v)
    q_v = np.minimum.accumulate(q_v)
    z = np.array(patron) * q_v / tau_v
    theta = angulos_de(z)

    from vqaudit.ansatz import paper_closed_form
    from vqaudit.weights import expvals_to_weights

    w = expvals_to_weights(paper_closed_form(theta))
    return OptimoCertificado(coste=_coste(w, mu, cov), pesos=w, patron=patron,
                             piezas_factibles=factibles, theta=theta)
