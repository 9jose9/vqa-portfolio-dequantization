"""Cuantas configuraciones se han probado, y que hace eso con el mejor resultado.

Holm controla el error por familia dentro de una comparacion declarada. No
controla la busqueda: este trabajo ha evaluado universos, semillas, presupuestos,
ansatze, entrelazadores, niveles de coste y cientos de permutaciones, todo sobre
los MISMOS meses. El mejor resultado de una busqueda asi supera al azar aunque no
haya ningun efecto, y por eso hay que deflactarlo.

La idea es la del Deflated Sharpe Ratio de Bailey y Lopez de Prado (2014),
adaptada aqui a la comparacion pareada contra 1/N: en lugar de preguntar si el
mejor estadistico observado supera al umbral de una sola prueba, se pregunta si
supera al **maximo esperado por azar** dadas N configuraciones correlacionadas.

La correlacion no se supone: se estima de las series mensuales de las propias
configuraciones, que estan disponibles porque todas ven los mismos meses.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

EULER = 0.5772156649015329


def expected_max_independent(n_trials: int) -> float:
    """Maximo esperado de `n` normales estandar independientes.

    Aproximacion de Bailey y Lopez de Prado, exacta hasta o(1) y muy buena ya
    para n del orden de la decena.
    """
    if n_trials < 2:
        return 0.0
    a = stats.norm.ppf(1.0 - 1.0 / n_trials)
    b = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float((1.0 - EULER) * a + EULER * b)


def prob_max_below(z: float, n_trials: int, rho: float = 0.0, n_nodes: int = 96) -> float:
    """`P(max de n normales equicorreladas <= z)`.

    Con correlacion `rho` las configuraciones comparten un factor comun, de modo
    que el maximo se comporta como si hubiera menos pruebas de las que hay.
    Ignorarlo deflactaria de mas y convertiria la correccion en un castigo
    arbitrario.

    Se integra sobre el factor comun con cuadratura de Gauss-Hermite en la
    version probabilistica, y se acumulan logaritmos para que `n` grande no
    desborde.
    """
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho debe estar en [0, 1)")
    if n_trials < 1:
        raise ValueError("hacen falta al menos una configuracion")
    if rho == 0.0:
        return float(np.exp(n_trials * stats.norm.logcdf(z)))

    nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
    weights = weights / np.sqrt(2.0 * np.pi)
    inner = (z - np.sqrt(rho) * nodes) / np.sqrt(1.0 - rho)
    return float(np.sum(weights * np.exp(n_trials * stats.norm.logcdf(inner))))


def deflated_pvalue(z_observed: float, n_trials: int, rho: float = 0.0) -> float:
    """Probabilidad de observar un maximo tan grande por azar con `n` pruebas."""
    return float(1.0 - prob_max_below(z_observed, n_trials, rho))


def critical_z(n_trials: int, rho: float = 0.0, level: float = 0.05,
               lo: float = 0.0, hi: float = 12.0) -> float:
    """Umbral que el mejor estadistico debe superar tras deflactar."""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if prob_max_below(mid, n_trials, rho) < 1.0 - level:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def average_correlation(series: dict[str, np.ndarray] | np.ndarray) -> float:
    """Correlacion media fuera de la diagonal entre configuraciones.

    Recibe las series mensuales de cada configuracion. Estimarla es preferible
    a suponerla: aqui las configuraciones comparten universo y periodo, asi que
    la correlacion es alta y suponer independencia deflactaria de mas.
    """
    matrix = np.column_stack(list(series.values())) if isinstance(series, dict) \
        else np.asarray(series, dtype=float)
    if matrix.shape[1] < 2:
        return 0.0
    corr = np.corrcoef(matrix, rowvar=False)
    off = corr[~np.eye(len(corr), dtype=bool)]
    return float(np.clip(np.nanmean(off), 0.0, 0.999))


def effective_trials(n_trials: int, rho: float) -> float:
    """Numero de pruebas independientes equivalente.

    Se define como el `m` cuyo maximo esperado bajo independencia iguala al
    maximo esperado de `n` pruebas con correlacion `rho`. Es la cifra que hay
    que reportar: decir "se probaron 400 configuraciones" exagera si todas
    miden casi lo mismo.
    """
    if n_trials < 2:
        return float(n_trials)
    target = critical_z(n_trials, rho, level=0.5)
    lo, hi = 1.0, float(n_trials)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if expected_max_independent(int(round(mid))) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
