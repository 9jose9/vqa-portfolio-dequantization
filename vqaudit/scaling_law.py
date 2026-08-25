"""Como crece el sesgo hacia 1/N con el numero de activos.

Es una propiedad del **mapa de lectura**, no de los datos, asi que se puede
derivar y no hace falta ningun backtest para establecerla.

Con `theta_i ~ N(0, sigma^2)` independientes, el valor esperado de un coseno es

    E[cos theta] = exp(-sigma^2 / 2)

--la funcion caracteristica de la normal evaluada en 1--, y como la lectura es un
producto de cosenos independientes,

    E[<Z_k>] = exp(-sigma^2 / 2)^k = exp(-k sigma^2 / 2)

Decae **exponencialmente** con la posicion en la cadena. Y el mapa de pesos manda
`<Z_k> -> 0` a peso uniforme, de modo que cuantos mas activos haya, mayor
fraccion de ellos cae en la cola saturada y mas se parece la cartera a 1/N.

Dos consecuencias contrastables, y ninguna necesita datos de mercado:

  1. La fraccion del camino hacia 1/N **crece monotonamente con n** y tiende a 1.
  2. La escala de la inicializacion la gobierna: `sigma` pequeno satura antes,
     `sigma` grande mas tarde. La longitud caracteristica es `2 / sigma^2`.

La segunda importa porque `sigma = 1` no es una eleccion justificada en ningun
sitio: es el valor por defecto de `randn`.
"""
from __future__ import annotations

import numpy as np

from vqaudit.fast import closed_form_batch, weights_batch


def expected_expval(k: int, sigma: float = 1.0) -> float:
    """`E[<Z_k>] = exp(-k sigma^2 / 2)`, con k contando desde uno."""
    return float(np.exp(-k * sigma**2 / 2.0))


def saturation_length(sigma: float = 1.0) -> float:
    """Posicion en la que `E[<Z_k>]` cae a `1/e`. Es `2 / sigma^2`."""
    return 2.0 / sigma**2


def equal_weight_fraction_batch(weights: np.ndarray) -> np.ndarray:
    """Fraccion del camino hacia 1/n, por filas. 1 es exactamente 1/n."""
    n = weights.shape[1]
    l1 = np.abs(weights - 1.0 / n).sum(axis=1)
    return 1.0 - l1 / (2.0 * (1.0 - 1.0 / n))


def measure(n: int, sigma: float = 1.0, n_draws: int = 4000, seed: int = 0) -> dict:
    """Simula la inicializacion y mide donde cae la cartera."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(scale=sigma, size=(n_draws, n))
    weights = weights_batch(closed_form_batch(theta))
    fractions = equal_weight_fraction_batch(weights)
    z = closed_form_batch(theta)
    # Se reportan las dos medias y no una. La FIRMADA es la que la derivacion
    # predice, `exp(-k sigma^2 / 2)`. La ABSOLUTA es mayor --el coseno cambia de
    # signo, asi que E[|prod|] > |E[prod]|-- y es la que gobierna cuanto se
    # aparta de cero un peso concreto. Confundirlas hace que la comprobacion
    # contra la teoria falle por una razon que no es un error del modelo.
    return {
        "n": n,
        "sigma": sigma,
        "fraccion_media": float(fractions.mean()),
        "fraccion_sd": float(fractions.std(ddof=1)),
        "expval_ultimo_firmado": float(z.mean(axis=0)[-1]),
        "expval_ultimo_absoluto": float(np.abs(z).mean(axis=0)[-1]),
        "expval_ultimo_teorico": expected_expval(n, sigma),
    }


def curve(ns, sigma: float = 1.0, **kw) -> list[dict]:
    return [measure(n, sigma, **kw) for n in ns]
