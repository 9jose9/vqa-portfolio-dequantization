"""Que carteras alcanza realmente la lectura del articulo auditado.

El argumento del simplex acota al circuito POR ARRIBA: su salida es un punto de
`Delta^{n-1}` y `n-1` numeros clasicos la reproducen, luego no hay ventaja de
expresividad. La reciproca --que el circuito alcance cualquier cartera-- no se
sigue, y es falsa.

De la forma cerrada, `|<Z_k>| = prod_{i<=k} |cos theta_i|` es un producto de
factores en [0,1] y por tanto **no creciente en k**. La lectura queda confinada a

    R = { z : |z_1| >= |z_2| >= ... >= |z_n| }

y todo z de R se alcanza, con `cos theta_1 = z_1` y `cos theta_k = z_k/z_{k-1}`.
La contencion es exacta, no una cota.

Bajo el mapa de pesos `w propto (1-z)/2`, escribiendo `u_i = (1-z_i)/2` y
`c = sum u_i`, se tiene `u = c*w`, y la condicion es que `|c*w_i - 1/2|` sea no
creciente. Elevando al cuadrado cada par consecutivo y cancelando `c>0`:

    (w_i - w_{i+1}) * [ c*(w_i + w_{i+1}) - 1 ] >= 0

Cada par consecutivo impone una SEMIRRECTA sobre un unico escalar `c`. La cartera
es alcanzable si y solo si las `n-1` semirrectas se cortan. Con `n-1`
restricciones y un solo grado de libertad el sistema se sobredetermina, y por eso
la fraccion alcanzable colapsa con `n`.
"""
from __future__ import annotations

import numpy as np

# Tolerancia FIJA y declarada. Importa: hay carteras cuyo intervalo factible
# degenera a un punto (L == U), y sin fijarla el recuento de ventanas
# alcanzables baila segun el orden de operaciones en punto flotante.
TOL = 1e-9


def feasible_interval(weights: np.ndarray) -> tuple[float, float]:
    """Intervalo `[L, U]` de escalas `c` que hacen alcanzable a `weights`.

    Vacio (``L > U``) si la cartera no es alcanzable. La amplitud ``U - L`` mide
    cuanto margen hay, y vale cero justo en los casos de filo de navaja.
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) < 2:
        raise ValueError("hacen falta al menos dos pesos")
    if np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("los pesos deben ser finitos y no negativos")

    diff = w[:-1] - w[1:]
    summ = w[:-1] + w[1:]

    lo, hi = 0.0, 1.0 / w.max()
    if np.any(diff > TOL):
        lo = max(lo, float((1.0 / summ[diff > TOL]).max()))
    if np.any(diff < -TOL):
        hi = min(hi, float((1.0 / summ[diff < -TOL]).min()))
    return lo, hi


def is_reachable(weights: np.ndarray) -> bool:
    """Si la lectura de producto acumulado alcanza `weights` exactamente."""
    lo, hi = feasible_interval(weights)
    return lo <= hi + TOL


def are_reachable(weights: np.ndarray) -> np.ndarray:
    """`is_reachable` sobre un lote `(m, n)` de carteras, vectorizado.

    Hace falta porque las fracciones de la tabla son del orden de `1e-5` y
    estimarlas exige millones de sorteos: con un bucle en Python no se llega.
    El test comprueba que coincide con la version escalar.
    """
    w = np.atleast_2d(np.asarray(weights, dtype=float))
    diff = w[:, :-1] - w[:, 1:]
    inv = 1.0 / (w[:, :-1] + w[:, 1:])
    lo = np.where(diff > TOL, inv, 0.0).max(axis=1)
    hi = np.minimum(np.where(diff < -TOL, inv, np.inf).min(axis=1),
                    1.0 / w.max(axis=1))
    return lo <= hi + TOL


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de Wilson. Se usa porque sigue teniendo sentido con 0 aciertos,
    que es el caso de `n >= 12`, donde el intervalo normal daria `[0, 0]` y
    afirmaria una imposibilidad que el muestreo no establece."""
    p = hits / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), centre + half


def reachable_fraction(n: int, n_draws: int = 2_000_000, seed: int = 0,
                       chunk: int = 200_000) -> tuple[float, float, float]:
    """Fraccion del simplex alcanzable, con su intervalo al 95 %.

    Es la cifra de la tabla del articulo: 0,54 en n=3, 3,50e-5 en n=9, y ningun
    sorteo alcanzable desde n=12 --- lo cual ACOTA la fraccion por debajo de
    2e-6, no establece que sea cero.
    """
    rng = np.random.default_rng(seed)
    hits = 0
    done = 0
    while done < n_draws:
        size = min(chunk, n_draws - done)
        hits += int(are_reachable(rng.dirichlet(np.ones(n), size=size)).sum())
        done += size
    lo, hi = wilson_interval(hits, n_draws)
    return hits / n_draws, lo, hi


def is_reachable_bruteforce(weights: np.ndarray, n_grid: int = 200_000) -> bool:
    """La misma pregunta por busqueda directa en malla sobre `c`.

    Existe para no depender de la manipulacion algebraica: si el criterio
    cerrado tuviera un error de signo, esta ruta no lo compartiria.

    **La comparacion va sin holgura, y la malla no arranca en cero.** Con `c`
    tendiendo a cero todos los `|c w_i - 1/2|` tienden a 1/2, de modo que las
    diferencias se anulan como `O(c)`: cualquier tolerancia ABSOLUTA declara
    entonces alcanzable a casi cualquier cartera. El limite `c -> 0` no es
    alcanzable, es degenerado --- alli `u -> 0` y el vector de pesos deja de
    estar definido.
    """
    w = np.asarray(weights, dtype=float)
    hi = 1.0 / w.max()
    cs = np.linspace(hi * 1e-6, hi, n_grid)
    u = np.abs(np.outer(cs, w) - 0.5)
    return bool(np.any(np.all(np.diff(u, axis=1) <= 0.0, axis=1)))


def reachable_fraction_bruteforce(n: int, n_draws: int = 2_000, seed: int = 0,
                                  n_grid: int = 200_000) -> float:
    """La fraccion por la ruta de malla. Varios ordenes de magnitud mas lenta,
    asi que sirve para validar, no para estimar las fracciones pequenas."""
    rng = np.random.default_rng(seed)
    draws = rng.dirichlet(np.ones(n), size=n_draws)
    return float(np.mean([is_reachable_bruteforce(w, n_grid) for w in draws]))
