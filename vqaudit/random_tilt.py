"""Carteras que se desvian de 1/N sin mirar los datos.

Es el control que decide como interpretar la ventaja del VQA sobre la
equiponderada.

El universo del articulo auditado se eligio en 2025 y se backtestea desde 2016,
de modo que incluye a los supervivientes: NVDA, AAPL y MSFT entre ellos. En un
universo asi, **cualquier** desviacion respecto de 1/N tiene esperanza positiva
frente a 1/N, porque hay una probabilidad razonable de sobreponderar a los que
resultaron ganar. No hace falta ningun algoritmo para conseguirlo.

Este modulo genera carteras con la MISMA magnitud de desviacion que produce el
VQA, medida en distancia L1 a la equiponderada, pero construidas con ruido puro:
no ven precios, ni retornos, ni covarianzas. Si rinden como el VQA, entonces la
ventaja del VQA sobre 1/N no es del algoritmo, es del universo.
"""
from __future__ import annotations

import numpy as np

from vqaudit.weights import distance_to_equal_weight


def tilted_portfolio(n: int, strength: float, rng: np.random.Generator) -> np.ndarray:
    """1/n mas ruido gaussiano, recortado al simplex."""
    w = np.ones(n) / n + strength * rng.normal(size=n) / n
    w = np.clip(w, 0.0, None)
    total = w.sum()
    return np.ones(n) / n if total <= 0 else w / total


def calibrate_strength(n: int, target_l1: float, seed: int = 0,
                       n_draws: int = 2000, tol: float = 1e-3) -> float:
    """Intensidad de ruido cuya distancia L1 media iguala la del VQA.

    Se busca por biseccion porque la relacion entre intensidad y distancia no
    tiene forma cerrada una vez interviene el recorte al simplex. Igualar la
    distancia es lo que hace justo el control: dos carteras que se apartan lo
    mismo de 1/N, una guiada por los datos y otra no.
    """
    rng = np.random.default_rng(seed)
    mean_l1 = lambda s: float(np.mean(
        [distance_to_equal_weight(tilted_portfolio(n, s, rng)) for _ in range(n_draws)]
    ))

    lo, hi = 0.0, 1.0
    while mean_l1(hi) < target_l1:
        hi *= 2.0
        if hi > 1e4:
            raise ValueError("no se alcanza la distancia objetivo")

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mean_l1(mid) < target_l1:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def random_tilt_strategy(strength: float, seed: int = 0):
    """Estrategia de backtest que ignora por completo la ventana de precios.

    El generador se crea una vez y avanza entre rebalanceos, de modo que la
    cartera cambia cada mes y el turnover es comparable al de una estrategia de
    verdad. Fijarlo por rebalanceo daria turnover cero y no seria control de
    nada.
    """
    rng = np.random.default_rng(seed)

    def strategy(window):
        return tilted_portfolio(window.shape[1], strength, rng), False

    return strategy


def frozen_tilt_strategy(strength: float, seed: int = 0):
    """Una unica cartera aleatoria, mantenida todo el backtest.

    Separa dos cosas que se confunden: el efecto de estar desviado de 1/N y el
    efecto de rotar. Esta no rota nada, asi que su turnover es cero como el de
    la equiponderada.
    """
    rng = np.random.default_rng(seed)
    fixed = None

    def strategy(window):
        nonlocal fixed
        if fixed is None:
            fixed = tilted_portfolio(window.shape[1], strength, rng)
        return fixed, False

    return strategy
