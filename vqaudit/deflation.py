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


# --------------------------------------------------------------------------
# Version sin suponer equicorrelacion
# --------------------------------------------------------------------------

def empirical_max_distribution(
    correlation: np.ndarray,
    n_configs: int,
    n_draws: int = 40_000,
    seed: int = 0,
) -> np.ndarray:
    """Distribucion del maximo bajo la nula usando la correlacion REAL.

    `prob_max_below` supone que todas las configuraciones estan igualmente
    correlacionadas entre si, que es una aproximacion comoda pero falsa: las
    semillas de un mismo metodo se parecen mucho mas entre si que a un metodo
    distinto. Aqui se sustituye la aproximacion por simulacion directa a partir
    de la matriz observada.

    Cuando hay mas configuraciones contabilizadas que series disponibles --que es
    el caso, 967 frente a nueve-- se replica la estructura de bloques observada
    hasta alcanzar `n_configs`, lo cual conserva la heterogeneidad de la
    correlacion en lugar de aplanarla a su media.
    """
    corr = np.asarray(correlation, dtype=float)
    k = len(corr)
    if n_configs < k:
        corr = corr[:n_configs, :n_configs]
        k = n_configs

    # Los bloques de la DIAGONAL reciben la correlacion observada, que conserva
    # su heterogeneidad interna. Los de fuera reciben la correlacion media entre
    # configuraciones.
    #
    # Es importante no usar `np.kron(ones, corr)` aqui, que fue el primer
    # intento: esa construccion pone `corr[a, a] = 1` en los bloques fuera de la
    # diagonal, es decir crea copias PERFECTAMENTE correlacionadas, y entonces el
    # numero efectivo de pruebas se queda clavado en `k` por muchas
    # configuraciones que se declaren. El umbral salia plano en n y la deflacion
    # habria resultado demasiado indulgente.
    off_mean = float(corr[~np.eye(k, dtype=bool)].mean()) if k > 1 else 0.0
    reps = int(np.ceil(n_configs / k))
    big = np.full((reps * k, reps * k), off_mean)
    for i in range(reps):
        big[i * k:(i + 1) * k, i * k:(i + 1) * k] = corr
    np.fill_diagonal(big, 1.0)
    big = big[:n_configs, :n_configs]

    # Proyeccion al cono PSD: replicar bloques puede sacar de el.
    eigenvalues, vectors = np.linalg.eigh(big)
    eigenvalues = np.maximum(eigenvalues, 1e-10)
    factor = vectors * np.sqrt(eigenvalues)

    rng = np.random.default_rng(seed)
    maxima = np.empty(n_draws)
    chunk = max(1, 2_000_000 // n_configs)
    done = 0
    while done < n_draws:
        size = min(chunk, n_draws - done)
        draws = rng.standard_normal((size, n_configs)) @ factor.T
        draws /= np.sqrt(np.diag(big))
        maxima[done:done + size] = draws.max(axis=1)
        done += size
    return maxima


def empirical_deflated_pvalue(z_observed: float, maxima: np.ndarray) -> float:
    """Valor p deflactado a partir de la distribucion simulada del maximo."""
    return float((np.asarray(maxima) >= z_observed).mean())


def empirical_critical_z(maxima: np.ndarray, level: float = 0.05) -> float:
    return float(np.quantile(np.asarray(maxima), 1.0 - level))


def pairwise_correlation_matrix(series: dict) -> "tuple[np.ndarray, list[str]]":
    """Matriz de correlacion entre configuraciones de **distinta longitud**.

    `average_correlation` apila las series en una matriz, lo cual exige que todas
    tengan el mismo numero de meses. En cuanto se cruzan universos deja de ser
    cierto --u5 arranca en 2018 y sectores en 2004-- y revienta con un
    `ValueError` de dimensiones. Ese fallo estuvo vivo desde el principio y hacia
    que la deflacion **cruzando universos no se calculase nunca**: el CSV se
    escribia antes del bloque de contabilidad, de modo que solo se perdia el
    resumen impreso y nadie lo notaba.

    Aqui se alinea por fecha y se correlaciona por pares sobre los meses que
    ambas comparten, que es lo que corresponde: dos brazos de universos distintos
    sí compiten sobre el calendario que solapan, y suponerlos incorrelacionados
    deflactaria de mas.

    Recibe `{nombre: pandas.Series indexada por fecha}`.
    """
    import pandas as pd

    frame = pd.DataFrame(series)
    corr = frame.corr(min_periods=12).to_numpy(dtype=float)
    # Pares sin solape suficiente quedan NaN. Se tratan como incorrelacionados,
    # que es la hipotesis conservadora: baja la correlacion media y por tanto
    # SUBE el umbral.
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    return corr, list(frame.columns)


def average_off_diagonal(corr: np.ndarray) -> float:
    """Correlacion media fuera de la diagonal de una matriz ya calculada."""
    corr = np.asarray(corr, dtype=float)
    if len(corr) < 2:
        return 0.0
    off = corr[~np.eye(len(corr), dtype=bool)]
    return float(np.clip(np.nanmean(off), 0.0, 0.999))
