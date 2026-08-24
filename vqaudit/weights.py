"""Del observable medido a los pesos de la cartera.

Este mapa es donde se decide todo, y es comun a buena parte de la literatura de
optimizacion cuantica de carteras (Woerner y Egger 2019, y quienes lo siguen):

    w_i = (1 - <Z_i>) / 2,   normalizado a suma uno

Tiene dos propiedades que el trabajo audita y que no suelen enunciarse:

1. **Depende del orden de los activos.** En cualquier ansatz cuya capa de
   entrelazamiento no sea simetrica bajo permutacion de cables --la cadena de
   CNOTs no lo es-- reordenar los activos cambia la cartera. Un optimizador de
   carteras cuyo resultado dependa del orden alfabetico de los tickers tiene un
   problema, y es contrastable: `permutation_dispersion`.

2. **Empuja hacia la equiponderacion.** Cuando `<Z_i> -> 0`, todos los pesos
   tienden a 1/2 antes de normalizar, es decir, a 1/n despues. En el ansatz del
   articulo el producto acumulado de cosenos decae geometricamente, de modo que
   los activos del final de la cadena reciben pesos practicamente identicos.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9


def expvals_to_weights(expvals: np.ndarray) -> np.ndarray:
    """El mapa del articulo auditado, replicado incluido su orden de operaciones.

    Se conserva la secuencia original --normalizar, recortar negativos y volver
    a normalizar-- porque cambiarla cambiaria los numeros, y el objetivo aqui es
    reproducir, no mejorar.
    """
    w = (1.0 - np.asarray(expvals, dtype=float)) / 2.0
    w = w / (w.sum() + EPS)
    w = np.clip(w, 0.0, None)
    total = w.sum()
    if not np.isfinite(total) or total <= EPS:
        return np.ones(len(w)) / len(w)
    return w / total


def softmax_weights(theta: np.ndarray) -> np.ndarray:
    """Parametrizacion clasica que cubre el simplex ENTERO con n parametros.

    Es la referencia de expresividad: si el circuito no alcanza carteras que
    esta no alcance --y no puede, porque esta las alcanza todas-- entonces la
    ventaja cuantica no puede ser de representacion.
    """
    t = np.asarray(theta, dtype=float)
    e = np.exp(t - t.max())
    return e / e.sum()


def distance_to_equal_weight(w: np.ndarray) -> float:
    """Distancia L1 a la cartera equiponderada."""
    n = len(w)
    return float(np.abs(np.asarray(w, dtype=float) - 1.0 / n).sum())


def max_distance_to_equal_weight(n: int) -> float:
    """Cota superior de la distancia anterior, alcanzada al concentrar todo en
    un activo. Sirve para expresar la distancia como fraccion del recorrido."""
    return 2.0 * (1.0 - 1.0 / n)


def equal_weight_fraction(w: np.ndarray) -> float:
    """Que fraccion del camino hacia la equiponderada recorre esta cartera.

    1.0 es exactamente 1/n; 0.0 es concentracion total en un activo.
    """
    n = len(w)
    return 1.0 - distance_to_equal_weight(w) / max_distance_to_equal_weight(n)
