"""El conjunto alcanzable: que la caracterizacion cerrada es la correcta."""
import numpy as np
import pytest

from vqaudit.ansatz import paper_closed_form
from vqaudit.reach import (are_reachable, feasible_interval, is_reachable,
                           is_reachable_bruteforce, reachable_fraction,
                           wilson_interval)
from vqaudit.weights import expvals_to_weights


def test_la_magnitud_del_producto_acumulado_no_crece():
    """La premisa de todo el argumento."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        z = paper_closed_form(rng.normal(size=12))
        assert np.all(np.diff(np.abs(z)) <= 1e-12)


def test_lo_que_produce_el_circuito_es_alcanzable():
    """Condicion necesaria: el criterio no puede rechazar su propia salida."""
    rng = np.random.default_rng(1)
    for _ in range(300):
        w = expvals_to_weights(paper_closed_form(rng.normal(size=9)))
        assert is_reachable(w)


def test_los_vertices_son_alcanzables():
    """El articulo afirma que el mapa llega a los vertices. Es cierto."""
    for n in (5, 9, 15):
        for k in (0, n - 1):
            w = np.zeros(n)
            w[k] = 1.0
            assert is_reachable(w)


def test_la_equiponderada_es_alcanzable():
    for n in (4, 9, 32):
        assert is_reachable(np.ones(n) / n)


@pytest.mark.parametrize("n", [3, 4, 5, 6, 9])
def test_criterio_cerrado_coincide_con_busqueda_en_malla(n):
    """Las dos rutas coinciden SORTEO A SORTEO, no solo en agregado.

    Es el contraste fuerte: un error de signo en el algebra no sobreviviria a
    esto. Comparar solo las fracciones dejaria pasar errores compensados.
    """
    rng = np.random.default_rng(7)
    for w in rng.dirichlet(np.ones(n), size=120):
        assert is_reachable(w) == is_reachable_bruteforce(w, n_grid=40_000)


def test_la_fraccion_alcanzable_colapsa_con_n():
    """El resultado de la tabla del articulo."""
    assert reachable_fraction(3, n_draws=40_000, seed=3)[0] > 0.45
    assert reachable_fraction(6, n_draws=40_000, seed=3)[0] < 0.05
    assert reachable_fraction(12, n_draws=40_000, seed=3)[0] < 1e-3


def test_version_vectorizada_coincide_con_la_escalar():
    """`are_reachable` es lo que produce la tabla; debe dar lo mismo que la via
    escalar, que es la que esta contrastada contra la busqueda en malla."""
    rng = np.random.default_rng(123)
    for n in (3, 4, 7, 9, 15):
        w = rng.dirichlet(np.ones(n), size=2000)
        esperado = np.array([is_reachable(x) for x in w])
        assert (are_reachable(w) == esperado).all()


def test_wilson_no_afirma_imposibilidad_con_cero_aciertos():
    lo, hi = wilson_interval(0, 2_000_000)
    assert lo == 0.0
    assert 0 < hi < 1e-5


def test_existe_una_cartera_inalcanzable_explicita():
    """Un contraejemplo a mano, para que el resultado no dependa del muestreo.

    Los dos pesos minusculos del centro exigen c >= 103, y el primer par exige
    c <= 1.34. Las semirrectas no se cortan.
    """
    w = np.array([0.2993, 0.4488, 0.0087, 0.0010, 0.2422])
    lo, hi = feasible_interval(w)
    assert lo > hi
    assert not is_reachable(w)
    assert not is_reachable_bruteforce(w)


def test_el_intervalo_factible_puede_degenerar_a_un_punto():
    """Los casos de filo de navaja existen, y por eso la tolerancia se fija."""
    rng = np.random.default_rng(11)
    anchos = [np.subtract(*reversed(feasible_interval(rng.dirichlet(np.ones(5)))))
              for _ in range(4000)]
    anchos = [a for a in anchos if a >= 0]
    assert min(anchos) < 5e-3


def test_el_tope_del_intervalo_importa():
    """Las semirrectas pueden cortarse FUERA del intervalo admisible.

    Ejemplo de un revisor de QMI: para w = (0.6, 0.3, 0.1) las dos semirrectas
    son c >= 10/9 y c >= 5/2 y se cortan, pero c no puede pasar de
    1/max(w) = 5/3. La cartera no es alcanzable, y el criterio lo dice solo si
    aplica el tope.
    """
    w = np.array([0.6, 0.3, 0.1])
    lo, hi = feasible_interval(w)
    assert lo == pytest.approx(2.5)
    assert hi == pytest.approx(5.0 / 3.0)
    assert not is_reachable(w)
    assert not is_reachable_bruteforce(w)


@pytest.mark.parametrize("n", [3, 5, 9, 15, 32])
def test_una_cartera_ordenada_de_menor_a_mayor_siempre_es_alcanzable(n):
    """Con pesos no decrecientes toda restriccion es una cota superior sobre c.

    De aqui sale la cota 1/n! para la fraccion alcanzable con el orden fijo, y
    que la union sobre los n! ordenes cubre el simplex.
    """
    rng = np.random.default_rng(n)
    w = np.sort(rng.dirichlet(np.ones(n), size=2000), axis=1)
    assert are_reachable(w).all()
    lo, hi = feasible_interval(w[0])
    assert lo == 0.0 and hi > 0.0


def test_la_fraccion_estimada_respeta_la_cota_factorial():
    """La tabla del articulo no puede quedar por debajo de 1/n!."""
    from math import factorial
    for n in (3, 4, 5, 6):
        frac, _, hi = reachable_fraction(n, n_draws=200_000, seed=1)
        assert hi >= 1.0 / factorial(n)
        assert frac >= 1.0 / factorial(n)
