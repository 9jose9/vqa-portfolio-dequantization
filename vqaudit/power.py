"""Que efecto habriamos podido detectar.

Sin esto, "no hay ventaja" y "no podemos verla" se confunden, y son afirmaciones
muy distintas. Un trabajo que concluye que un metodo no aporta tiene que decir
que tamano de aporte habria detectado con los datos que tiene.

La cuenta se hace sobre el estadistico ya usado --la diferencia de Sharpe con
error tipico de Ledoit-Wolf-- y contra los dos umbrales relevantes: el nominal,
y el deflactado por la busqueda. La diferencia entre ambos es en si misma un
resultado, porque cuantifica lo que cuesta contabilizar la multiplicidad.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from vqaudit.sharpe_test import sharpe_difference_se


def minimum_detectable_sharpe(
    a: np.ndarray,
    b: np.ndarray,
    threshold: float,
    power: float = 0.80,
) -> float:
    """Menor diferencia de Sharpe detectable con la potencia pedida.

    Se usa la aproximacion normal habitual: para que el estadistico supere el
    umbral con probabilidad `power`, el efecto verdadero debe valer al menos
    `(umbral + z_power) * se`.
    """
    se = sharpe_difference_se(a, b)
    return float((threshold + stats.norm.ppf(power)) * se)


def power_at(effect: float, se: float, threshold: float) -> float:
    """Probabilidad de superar el umbral si el efecto verdadero es `effect`."""
    return float(stats.norm.sf(threshold - effect / se))


def months_required(
    effect: float,
    se: float,
    n_months: int,
    threshold: float,
    power: float = 0.80,
) -> float:
    """Meses necesarios para detectar `effect` con la potencia pedida.

    El error tipico escala como `1/sqrt(T)`, asi que se reescala el observado.
    Es una extrapolacion y como tal hay que leerla: supone que la estructura de
    dependencia y los momentos se mantienen, cosa que en veinte anos mas de
    mercado no tiene por que ocurrir.
    """
    needed_se = effect / (threshold + stats.norm.ppf(power))
    if needed_se <= 0:
        return np.inf
    return float(n_months * (se / needed_se) ** 2)


def summarise(a: np.ndarray, b: np.ndarray, thresholds: dict[str, float],
              power: float = 0.80) -> dict:
    """Resumen para una comparacion, contra varios umbrales."""
    se = sharpe_difference_se(a, b)
    observed = (a.mean() / a.std(ddof=0)) - (b.mean() / b.std(ddof=0))
    out = {
        "meses": int(len(a)),
        "diferencia_observada": float(observed),
        "error_tipico": float(se),
        "z_observado": float(observed / se) if se > 0 else np.nan,
    }
    for name, threshold in thresholds.items():
        out[f"mde_{name}"] = (threshold + stats.norm.ppf(power)) * se
        out[f"potencia_{name}"] = power_at(observed, se, threshold)
        out[f"meses_para_lo_observado_{name}"] = months_required(
            abs(observed), se, len(a), threshold, power)
    return out
