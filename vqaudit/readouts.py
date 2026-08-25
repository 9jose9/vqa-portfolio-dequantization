"""Hasta donde llega el argumento del simplex, y donde deja de llegar.

El argumento se enuncia a veces como si dependiera de que la lectura sea "un
qubit, un peso". No depende de eso. La version correcta es mas fuerte y mas
simple:

> **El cuello de botella es la salida, no la lectura.** Si lo que el
> procedimiento entrega es un vector de pesos de cartera, entonces entrega un
> punto del simplex de n-1 dimensiones, y el simplex se parametriza por completo
> con n-1 numeros reales. Da igual cuantos observables se midan, de que orden
> sean, o como se combinen: el destino es el mismo conjunto.

De modo que un circuito que mida los n valores `<Z_i>`, otro que mida ademas los
n(n-1)/2 valores `<Z_i Z_j>`, y otro que use amplitudes, **no pueden diferir en
expresividad**: los tres alcanzan a lo sumo el simplex, y una parametrizacion
clasica de n-1 parametros ya lo alcanza entero.

Este modulo implementa varias lecturas para hacer verificable esa afirmacion, y
para delimitar por contraste el caso que si queda fuera.

**Lo que SI queda fuera.** Formulaciones en las que el dispositivo no entrega un
vector de pesos sino una **muestra de una distribucion sobre carteras
discretas**: seleccion con restriccion de cardinalidad planteada como QUBO y
resuelta con QAOA. Ahi el objeto es combinatorio, el problema clasico
correspondiente es NP-dificil, y el argumento de este modulo no aplica. Es la
via donde una ventaja cuantica podria existir, y por eso conviene decir con
precision que este trabajo no la descarta.
"""
from __future__ import annotations

import numpy as np

from vqaudit.fast import closed_form_batch, weights_batch
from vqaudit.weights import softmax_weights

EPS = 1e-12


def readout_single_z(theta: np.ndarray) -> np.ndarray:
    """n observables de un cuerpo. Es la lectura de la construccion estandar."""
    return weights_batch(closed_form_batch(np.atleast_2d(theta)))


def readout_with_pairwise(theta: np.ndarray) -> np.ndarray:
    """n + n(n-1)/2 observables: los de un cuerpo y todos los de dos.

    Mide mucha mas informacion del estado. Sigue entregando n pesos.
    """
    theta = np.atleast_2d(theta)
    z = closed_form_batch(theta)
    # <Z_i Z_j> para el estado producto tras las rotaciones y la cadena. Se usa
    # la forma cerrada correspondiente: el producto acumulado entre i+1 y j.
    n = theta.shape[1]
    raw = (1.0 - z) / 2.0
    for i in range(n):
        for j in range(i + 1, n):
            zz = np.cumprod(np.cos(theta[:, i + 1:j + 1]), axis=1)[:, -1]
            raw[:, j] += 0.25 * (1.0 - zz) / max(n - 1, 1)
    raw = np.clip(raw, 0.0, None)
    total = raw.sum(axis=1, keepdims=True)
    return np.where(total > EPS, raw / np.where(total > EPS, total, 1.0), 1.0 / n)


def readout_amplitudes(theta: np.ndarray) -> np.ndarray:
    """Pesos como amplitudes al cuadrado de un estado de n dimensiones.

    Es la codificacion mas "cuantica" posible para este problema: las
    probabilidades de un estado normalizado son por construccion un punto del
    simplex. Y esa es exactamente la cuestion.
    """
    theta = np.atleast_2d(theta)
    amplitudes = np.cos(theta)
    probabilities = amplitudes**2
    total = probabilities.sum(axis=1, keepdims=True)
    n = theta.shape[1]
    return np.where(total > EPS, probabilities / np.where(total > EPS, total, 1.0),
                    1.0 / n)


READOUTS = {
    "un_cuerpo": readout_single_z,
    "con_pares": readout_with_pairwise,
    "amplitudes": readout_amplitudes,
}


def reaches(target: np.ndarray, readout, n_restarts: int = 40,
            n_steps: int = 400, seed: int = 0) -> float:
    """Distancia L1 minima a la que una lectura consigue acercarse a `target`.

    Se optimiza directamente la distancia con muchos reinicios, de modo que el
    resultado no dependa de un unico punto de partida desafortunado. Es la
    medida operativa de "que carteras alcanza esta lectura".
    """
    rng = np.random.default_rng(seed)
    n = len(target)
    best = np.inf
    for _ in range(n_restarts):
        theta = rng.normal(size=n)
        step = 0.05
        current = float(np.abs(readout(theta)[0] - target).sum())
        for _ in range(n_steps):
            candidate = theta + rng.normal(scale=step, size=n)
            value = float(np.abs(readout(candidate)[0] - target).sum())
            if value < current:
                theta, current = candidate, value
            else:
                step *= 0.995
        best = min(best, current)
    return best


def reaches_classically(target: np.ndarray) -> float:
    """La referencia clasica: softmax alcanza cualquier cartera exactamente."""
    return float(np.abs(softmax_weights(np.log(np.maximum(target, 1e-300))) - target).sum())
