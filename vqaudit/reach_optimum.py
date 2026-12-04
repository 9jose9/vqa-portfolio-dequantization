"""The best Sharpe the readout can represent, computed without going through
the circuit's optimiser.

`scripts/run_reachability.py` compares the cost the circuit attains with the
control's optimum. That does not say how much of the gap is due to the optimum
not being representable and how much to the search not having found the best
portfolio that is. To separate the two we need the minimum of the cost over the
reachable set, obtained by a route that does not depend on training the circuit.

The reachable set (section 3.3 of the paper) is

    z = s * m,   s in {-1,+1}^n,   1 >= m_1 >= ... >= m_n >= 0,
    w proportional to u = (1 - z) / 2.

For a fixed sign pattern `s`, `u` sweeps out a polytope. The Sharpe ratio is
scale-invariant, so maximising it over that polytope is equivalent to

    minimise   y' Sigma y
    subject to mu' y = 1,
               y = (tau - s*q) / 2,   tau >= q_1 >= ... >= q_n >= 0,

which is a convex quadratic programme (the usual homogenisation of the
maximum-Sharpe problem). Its optimum is global, and the maximum Sharpe of the
piece is `1/sqrt(value)`. If it is infeasible, the piece contains no portfolio
with positive expected return. Enumerating the `2^n` patterns gives the global
optimum over the reachable set, up to the solver tolerance.

It is only viable for small `n`: nine assets are 512 programmes; thirty-two
would be 2^32.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

SOLVER_TOL = 1e-9


@dataclass
class OptimoCertificado:
    coste: float            # -Sharpe, in the same units as `negative_sharpe`
    pesos: np.ndarray
    patron: tuple | None    # signs of the winning pattern; None for the simplex
    piezas_factibles: int
    theta: np.ndarray | None = None


def _chol(cov: np.ndarray) -> np.ndarray:
    cov = np.asarray(cov, dtype=float)
    return np.linalg.cholesky(cov + 1e-12 * np.eye(len(cov)))


def optimo_simplex(mu: np.ndarray, cov: np.ndarray, solver: str = "CLARABEL") -> OptimoCertificado:
    """Maximum Sharpe over the whole simplex, as a convex programme."""
    import cvxpy as cp

    mu = np.asarray(mu, dtype=float)
    n = len(mu)
    if mu.max() <= 0:
        raise ValueError("no asset has positive expected return")
    lt = _chol(cov).T
    y = cp.Variable(n)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(lt @ y)), [mu @ y == 1, y >= 0])
    prob.solve(solver=solver)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"the solver returned {prob.status}")
    yv = np.clip(np.asarray(y.value, dtype=float), 0.0, None)
    w = yv / yv.sum()
    return OptimoCertificado(coste=_coste(w, mu, cov), pesos=w, patron=None, piezas_factibles=1)


def _coste(w: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> float:
    from vqaudit.optimise import negative_sharpe

    return float(negative_sharpe(w, mu, cov))


def angulos_de(z: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Inverse construction of section 3.3: angles that give the readout `z`."""
    z = np.asarray(z, dtype=float)
    cosenos = np.empty_like(z)
    cosenos[0] = z[0]
    for k in range(1, len(z)):
        cosenos[k] = z[k] / z[k - 1] if abs(z[k - 1]) > eps else 0.0
    return np.arccos(np.clip(cosenos, -1.0, 1.0))


def optimo_alcanzable(mu: np.ndarray, cov: np.ndarray, solver: str = "CLARABEL") -> OptimoCertificado:
    """Minimum of the cost over the reachable set, for the given order.

    Enumerates the `2^n` sign patterns and solves a convex programme for each.
    It also returns the angles that realise the optimum, so the value is
    bounded from both sides: from below by the enumeration, and from above
    because the circuit evaluated at those angles attains it.
    """
    import cvxpy as cp

    mu = np.asarray(mu, dtype=float)
    n = len(mu)
    if n > 16:
        raise ValueError("pattern enumeration is only feasible for n <= 16")
    if mu.max() <= 0:
        raise ValueError("no asset has positive expected return")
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
        raise RuntimeError("no feasible piece")
    patron, tau_v, q_v = mejor
    # It is projected onto the feasible region before reconstructing, because the
    # solver leaves violations of the order of its tolerance.
    q_v = np.clip(q_v, 0.0, tau_v)
    q_v = np.minimum.accumulate(q_v)
    z = np.array(patron) * q_v / tau_v
    theta = angulos_de(z)

    from vqaudit.ansatz import paper_closed_form
    from vqaudit.weights import expvals_to_weights

    w = expvals_to_weights(paper_closed_form(theta))
    return OptimoCertificado(coste=_coste(w, mu, cov), pesos=w, patron=patron,
                             piezas_factibles=factibles, theta=theta)
