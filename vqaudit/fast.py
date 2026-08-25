"""Version vectorizada del bucle de optimizacion.

El gradiente por diferencias finitas necesita `2n` evaluaciones del coste por
paso, y evaluarlas una a una desperdicia casi todo el tiempo en sobrecarga de
numpy. Aqui se construyen las `2n+1` perturbaciones como una matriz y se evaluan
de golpe.

Es puramente una aceleracion: el estimador es el MISMO gradiente por diferencias
centradas, con el mismo paso, y `tests/test_fast.py` comprueba que produce
exactamente la misma trayectoria de optimizacion que la version escalar. Sin esa
comprobacion no se podria usar, porque una discrepancia silenciosa cambiaria los
resultados sin que nadie lo notase.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9


def closed_form_batch(theta: np.ndarray) -> np.ndarray:
    """`<Z_k> = prod_{i<=k} cos(theta_i)` para un lote de parametros."""
    return np.cumprod(np.cos(np.atleast_2d(theta)), axis=1)


def weights_batch(expvals: np.ndarray) -> np.ndarray:
    """El mapa de pesos del articulo, aplicado por filas."""
    w = (1.0 - expvals) / 2.0
    w = w / (w.sum(axis=1, keepdims=True) + EPS)
    w = np.clip(w, 0.0, None)
    total = w.sum(axis=1, keepdims=True)
    n = w.shape[1]
    return np.where(total > EPS, w / np.where(total > EPS, total, 1.0), 1.0 / n)


def negative_sharpe_batch(weights: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    ret = weights @ mu
    var = np.einsum("bi,ij,bj->b", weights, cov, weights)
    return -ret / (np.sqrt(np.maximum(var, 0.0)) + EPS)


def _costs(theta_batch, mu, cov):
    return negative_sharpe_batch(weights_batch(closed_form_batch(theta_batch)), mu, cov)


def optimise_fast(
    n_params: int,
    mu: np.ndarray,
    cov: np.ndarray,
    budget: int = 100,
    stepsize: float = 0.01,
    seed: int = 42,
    h: float = 1e-6,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
):
    """Adam con gradiente por diferencias centradas, evaluado en lote.

    Devuelve `(pesos, coste_final)`. La inicializacion usa `RandomState(seed)`
    para coincidir exactamente con la version escalar.
    """
    theta = np.random.RandomState(seed).randn(n_params)
    m = np.zeros(n_params)
    v = np.zeros(n_params)
    steps = h * np.eye(n_params)

    for t in range(1, budget + 1):
        batch = np.vstack([theta + steps, theta - steps])
        values = _costs(batch, mu, cov)
        grad = (values[:n_params] - values[n_params:]) / (2.0 * h)

        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad * grad
        theta = theta - stepsize * (m / (1 - beta1**t)) / (np.sqrt(v / (1 - beta2**t)) + eps)

    weights = weights_batch(closed_form_batch(theta))[0]
    return weights, float(_costs(theta[None, :], mu, cov)[0])
