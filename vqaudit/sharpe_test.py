"""Contraste sobre diferencias de Sharpe.

El plan de analisis declara el Sharpe agregado como metrica primaria, pero hasta
aqui solo se contrastaban diferencias de retorno medio. Contrastar una cosa y
declarar otra es precisamente el tipo de descuido que este trabajo audita, asi
que se corrige.

El Sharpe es un cociente de momentos, de modo que su distribucion muestral no es
la del numerador. El error tipico ingenuo lo subestima, y con retornos que no
son normales ni independientes lo subestima mas todavia. Se implementa el
contraste de Ledoit y Wolf (2008), que aborda las dos cosas: metodo delta sobre
los cuatro momentos con estimador HAC de la varianza de largo plazo, y valor p
por bootstrap de bloques circulares estudentizado.

Referencia: Ledoit, O. y Wolf, M. (2008). *Robust performance hypothesis testing
with the Sharpe ratio*. Journal of Empirical Finance 15(5), 850-859.
"""
from __future__ import annotations

import numpy as np


def _moments(a: np.ndarray, b: np.ndarray):
    return np.array([a.mean(), b.mean(), (a**2).mean(), (b**2).mean()])


def _sharpe_difference(v: np.ndarray) -> float:
    """f(mu1, mu2, gamma1, gamma2) = s1 - s2, con s = mu / sqrt(gamma - mu^2)."""
    m1, m2, g1, g2 = v
    d1 = np.sqrt(max(g1 - m1**2, 1e-300))
    d2 = np.sqrt(max(g2 - m2**2, 1e-300))
    return float(m1 / d1 - m2 / d2)


def _gradient(v: np.ndarray) -> np.ndarray:
    m1, m2, g1, g2 = v
    d1 = max(g1 - m1**2, 1e-300) ** 1.5
    d2 = max(g2 - m2**2, 1e-300) ** 1.5
    return np.array([g1 / d1, -g2 / d2, -0.5 * m1 / d1, 0.5 * m2 / d2])


def _hac_covariance(y: np.ndarray, bandwidth: int | None = None) -> np.ndarray:
    """Covarianza de largo plazo con nucleo de Bartlett.

    El ancho de banda por defecto sigue la regla habitual `T^(1/3)`, que es la
    que usan Ledoit y Wolf como punto de partida. Con dependencia serial suave
    --que es lo que se observa aqui, autocorrelaciones de 0.16 a 0.23-- la
    eleccion exacta cambia poco el resultado, y se deja como parametro para
    poder comprobarlo.
    """
    y = np.asarray(y, dtype=float)
    T = len(y)
    if bandwidth is None:
        bandwidth = max(int(np.ceil(T ** (1.0 / 3.0))), 1)

    centred = y - y.mean(axis=0)
    psi = centred.T @ centred / T
    for lag in range(1, bandwidth + 1):
        weight = 1.0 - lag / (bandwidth + 1.0)
        gamma = centred[lag:].T @ centred[:-lag] / T
        psi += weight * (gamma + gamma.T)
    return psi


def sharpe_difference_se(a: np.ndarray, b: np.ndarray, bandwidth: int | None = None) -> float:
    """Error tipico de `s_a - s_b` por metodo delta con HAC."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    v = _moments(a, b)
    grad = _gradient(v)
    y = np.column_stack([a, b, a**2, b**2])
    psi = _hac_covariance(y, bandwidth)
    variance = float(grad @ psi @ grad) / len(a)
    return float(np.sqrt(max(variance, 0.0)))


def _circular_blocks(T: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Indices de un remuestreo por bloques circulares de longitud fija."""
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=n_blocks)
    idx = np.concatenate([(s + np.arange(block)) % T for s in starts])
    return idx[:T]


def sharpe_difference_test(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 5000,
    block: int = 6,
    seed: int = 0,
    bandwidth: int | None = None,
) -> dict:
    """Contraste de Ledoit-Wolf sobre `s_a - s_b = 0`.

    El bootstrap es **estudentizado**: cada remuestreo recalcula su propio error
    tipico y se compara el estadistico centrado, no la diferencia cruda. Sin
    estudentizar, el bootstrap heredaria el sesgo del estimador de varianza y el
    valor p no seria mejor que el asintotico.

    Los bloques circulares conservan la dependencia serial que un remuestreo
    observacion a observacion destruiria.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("las dos series deben estar emparejadas")

    observed = _sharpe_difference(_moments(a, b))
    se = sharpe_difference_se(a, b, bandwidth)

    # Caso degenerado: error tipico nulo. Ocurre con series identicas, y hay que
    # tratarlo explicitamente. Si se dejara pasar, el estadistico seria NaN,
    # toda comparacion contra el resultaria falsa, ningun remuestreo contaria
    # como extremo y el valor p degeneraria a 1/(n+1): el caso SIN diferencia
    # alguna saldria significativo.
    if not np.isfinite(se) or se <= 0.0:
        return {
            "sharpe_a": float(a.mean() / (a.std(ddof=0) + 1e-300)),
            "sharpe_b": float(b.mean() / (b.std(ddof=0) + 1e-300)),
            "diferencia": observed,
            "error_tipico": 0.0,
            "estadistico": np.nan,
            "p_bootstrap": 1.0 if abs(observed) < 1e-12 else np.nan,
            "n_remuestreos_validos": 0,
            "degenerado": True,
        }

    statistic = observed / se

    rng = np.random.default_rng(seed)
    T = len(a)
    extreme = 0
    valid = 0
    for _ in range(n_boot):
        idx = _circular_blocks(T, block, rng)
        ra, rb = a[idx], b[idx]
        boot_diff = _sharpe_difference(_moments(ra, rb))
        boot_se = sharpe_difference_se(ra, rb, bandwidth)
        if boot_se <= 0:
            continue
        valid += 1
        if abs((boot_diff - observed) / boot_se) >= abs(statistic):
            extreme += 1

    return {
        "sharpe_a": float(a.mean() / a.std(ddof=0)),
        "sharpe_b": float(b.mean() / b.std(ddof=0)),
        "diferencia": observed,
        "error_tipico": se,
        "estadistico": float(statistic),
        "p_bootstrap": float((extreme + 1) / (valid + 1)) if valid else np.nan,
        "n_remuestreos_validos": valid,
        "degenerado": False,
    }
