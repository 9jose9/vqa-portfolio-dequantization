"""Contrastes pareados y control de comparacion multiple.

Todas las estrategias se evaluan sobre las MISMAS ventanas y los mismos meses,
asi que las comparaciones son pareadas por construccion y hay que tratarlas como
tales: un contraste no pareado tiraria la reduccion de varianza que el diseno ya
regala e inflaria los errores tipicos.

El control de comparacion multiple no es un adorno. El articulo auditado reporta
tres universos por dos metodos por cinco anos y narra la mejor celda; sin
correccion, encontrar una celda favorable no es evidencia de nada.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    """Contraste pareado sobre la diferencia de retornos mensuales."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    t = float(d.mean() / se) if se > 0 else np.nan
    return {
        "n": n,
        "diferencia_media": float(d.mean()),
        "error_tipico": float(se),
        "t": t,
        "p": float(2 * stats.t.sf(abs(t), n - 1)) if np.isfinite(t) else np.nan,
        "ic95": (float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)),
    }


def holm_bonferroni(pvalues: dict[str, float], level: float = 0.05) -> dict:
    """Holm-Bonferroni: controla la tasa de error por familia sin suponer
    independencia, que es imprescindible aqui porque las estrategias comparten
    los mismos datos y sus contrastes estan muy correlacionados."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, rejected_so_far = {}, True
    for rank, (name, p) in enumerate(items):
        threshold = level / (m - rank)
        rejected_so_far = rejected_so_far and (p <= threshold)
        out[name] = {"p": p, "umbral": threshold, "rechaza": rejected_so_far}
    return out


def stationary_bootstrap_ci(d: np.ndarray, n_boot: int = 5000,
                            block: float = 6.0, seed: int = 0, alpha: float = 0.05):
    """Intervalo por bootstrap estacionario de Politis-Romano.

    Los retornos mensuales de una estrategia estan autocorrelacionados, asi que
    remuestrear observacion a observacion daria intervalos demasiado estrechos.
    El bloque geometrico de longitud media `block` conserva la dependencia
    local.
    """
    d = np.asarray(d, dtype=float)
    n = len(d)
    rng = np.random.default_rng(seed)
    p = 1.0 / block

    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(n, dtype=int)
        i = rng.integers(n)
        for t in range(n):
            idx[t] = i
            i = rng.integers(n) if rng.random() < p else (i + 1) % n
        means[b] = d[idx].mean()
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def sharpe_standard_error(returns: np.ndarray, periods_per_year: int = 12) -> float:
    """Error tipico del Sharpe (Lo, 2002), que el articulo auditado nunca reporta.

    Con doce observaciones mensuales el error tipico del Sharpe anualizado es del
    orden de la unidad, de modo que un Sharpe de 5.63 estimado sobre un ano no
    distingue nada.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    sr = r.mean() / (r.std(ddof=1) + 1e-12)
    return float(np.sqrt((1 + 0.5 * sr**2) / n) * np.sqrt(periods_per_year))


def holm_by_family(pvalues: dict[str, dict[str, float]], level: float = 0.05) -> dict:
    """Holm-Bonferroni aplicado **por familia**, que es como lo declara el plan.

    `ANALYSIS_PLAN.md` fija la familia = universo: los brazos de un universo se
    corrigen entre si y no contra los de otro, porque son los que compiten sobre
    los mismos meses. Corregir todo junto seria mas conservador pero responderia
    a otra pregunta.

    Existe porque durante un tiempo el proyecto declaro Holm sobre la metrica
    primaria --el Sharpe agregado-- y solo lo aplicaba sobre la secundaria, la
    diferencia de retorno medio, en `run_backtest`. Declarar un contraste y
    ejecutar otro es exactamente el descuido que este trabajo audita.

    Recibe `{familia: {brazo: p}}` y devuelve `{familia: {brazo: {...}}}`.
    """
    return {family: holm_bonferroni(ps, level) for family, ps in pvalues.items()}
