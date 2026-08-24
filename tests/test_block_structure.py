"""La cartera es una union de intervalos del orden en que se listan los activos.

Es el mecanismo que explica los resultados empiricos, y es un teorema, no una
observacion.

Sea `c_i = cos(theta_i)`. La lectura es `z_k = c_1 c_2 ... c_k`, y el peso sin
normalizar es `(1 - z_k)/2`. Cuando la optimizacion lleva los parametros a la
frontera --que es lo que ocurre al aumentar el presupuesto-- cada `c_i` tiende a
+1 o a -1, y entonces:

  * `z_k` vale +1 o -1, de modo que el peso vale 0 o 1 y, tras normalizar, todos
    los activos seleccionados reciben **el mismo peso**;
  * `z_k` cambia de signo exactamente en las posiciones donde `c_i = -1`, de modo
    que el conjunto seleccionado es una **union de intervalos contiguos** de la
    lista.

La cartera queda determinada por en que posiciones de la lista caen los cambios
de signo. Como la lista la ordena `yfinance` alfabeticamente, la cartera queda
determinada por el abecedario.
"""
import numpy as np
import pytest

from vqaudit.ansatz import paper_closed_form
from vqaudit.weights import expvals_to_weights


def _runs(mask):
    """Intervalos maximales de posiciones consecutivas marcadas."""
    out, start = [], None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _boundary_theta(signs):
    """theta tal que cos(theta_i) = signs_i, con signs en {-1, +1}."""
    return np.arccos(np.asarray(signs, dtype=float))


@pytest.mark.parametrize("seed", range(8))
def test_at_the_boundary_the_selected_assets_share_one_weight(seed):
    """Dentro de la cartera todos los pesos son iguales. No hay optimizacion de
    tamanos: solo seleccion de posiciones."""
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=12)
    w = expvals_to_weights(paper_closed_form(_boundary_theta(signs)))

    positive = w[w > 1e-9]
    assert len(positive) > 0
    np.testing.assert_allclose(positive, positive[0], atol=1e-12)


@pytest.mark.parametrize("seed", range(8))
def test_the_selection_is_a_union_of_contiguous_runs(seed):
    """El conjunto seleccionado son intervalos de la lista, no activos sueltos
    elegidos por sus propiedades."""
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=14)
    w = expvals_to_weights(paper_closed_form(_boundary_theta(signs)))
    mask = w > 1e-9

    runs = _runs(mask)
    assert runs, "alguna posicion debe quedar seleccionada"
    # Reconstruir la mascara a partir de los intervalos debe devolverla intacta.
    rebuilt = np.zeros_like(mask)
    for lo, hi in runs:
        rebuilt[lo: hi + 1] = True
    np.testing.assert_array_equal(mask, rebuilt)


def test_the_run_boundaries_sit_exactly_at_the_sign_flips():
    """Donde empieza y acaba cada bloque lo deciden las posiciones en que
    `cos(theta)` vale -1, y nada mas."""
    signs = np.ones(10)
    signs[[2, 6]] = -1.0
    w = expvals_to_weights(paper_closed_form(_boundary_theta(signs)))
    mask = w > 1e-9
    # z pasa a -1 en la posicion 2 y vuelve a +1 en la 6.
    assert _runs(mask) == [(2, 5)]


def test_a_single_sign_flip_selects_everything_after_it():
    signs = np.ones(9)
    signs[4] = -1.0
    w = expvals_to_weights(paper_closed_form(_boundary_theta(signs)))
    assert _runs(w > 1e-9) == [(4, 8)]


def test_no_sign_flip_selects_nothing_and_falls_back_to_equal_weight():
    """Con todos los cosenos a +1 el mapa da 0/0, y el original responde con
    pesos iguales. Es el otro extremo del mismo mecanismo."""
    w = expvals_to_weights(paper_closed_form(_boundary_theta(np.ones(8))))
    np.testing.assert_allclose(w, np.ones(8) / 8)


def test_relabelling_the_assets_relabels_the_portfolio():
    """La consecuencia que importa: los mismos parametros, aplicados a la misma
    cartera de activos listada en otro orden, seleccionan activos distintos.

    Se elige un bloque ASIMETRICO respecto al centro de la lista. Con uno
    simetrico el conjunto coincidiria por casualidad al invertir el orden, y el
    test no probaria nada.
    """
    signs = np.ones(8)
    signs[[1, 4]] = -1.0
    selected = expvals_to_weights(paper_closed_form(_boundary_theta(signs))) > 1e-9
    assert _runs(selected) == [(1, 3)], "bloque asimetrico respecto al centro"

    names = np.array(list("ABCDEFGH"))
    assert set(names[selected]) != set(names[::-1][selected])


def test_the_weights_converge_to_uniform_along_the_list():
    """Aun sin llegar a la frontera, el producto acumulado agrupa a los activos
    del final de la lista en pesos cada vez mas parecidos entre si.

    Se contrasta la convergencia, que es la afirmacion sustantiva, en lugar de
    un umbral fijo: cuanto mas al final de la lista se empiece a mirar, mas
    uniforme es lo que queda.
    """
    rng = np.random.default_rng(3)
    dispersion = []
    for start in (2, 5, 8, 11):
        cvs = []
        for _ in range(400):
            w = expvals_to_weights(paper_closed_form(rng.normal(size=15)))
            tail = w[start:]
            cvs.append(tail.std() / tail.mean())
        dispersion.append(float(np.mean(cvs)))

    assert np.all(np.diff(dispersion) < 0), f"deberia decrecer: {dispersion}"
    assert dispersion[-1] < 0.1 * dispersion[0]
