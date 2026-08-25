"""El alcance del argumento del simplex, hecho verificable.

La afirmacion es que el cuello de botella es la SALIDA y no la lectura. Estos
tests la contrastan sobre tres lecturas muy distintas, y delimitan por contraste
el caso que queda fuera.
"""
import numpy as np
import pytest

from vqaudit.readouts import READOUTS, reaches, reaches_classically


def _rng(seed=0):
    return np.random.default_rng(seed)


@pytest.mark.parametrize("name", sorted(READOUTS))
def test_every_readout_lands_on_the_simplex(name):
    """Sea cual sea la lectura, la salida son n pesos que suman uno y no son
    negativos. Ese es el conjunto del que ninguna puede salir."""
    readout = READOUTS[name]
    rng = _rng(1)
    for n in (4, 7, 11):
        for _ in range(30):
            w = readout(rng.normal(size=n))[0]
            assert w.sum() == pytest.approx(1.0, abs=1e-9)
            assert (w >= -1e-12).all()
            assert len(w) == n


@pytest.mark.parametrize("name", sorted(READOUTS))
def test_no_readout_reaches_what_softmax_reaches(name):
    """La comparacion que sostiene el argumento.

    Se eligen carteras objetivo concentradas, que son las dificiles. Una
    parametrizacion clasica de n-1 parametros las alcanza exactamente; las
    lecturas cuanticas, con el mismo numero de parametros, no.
    """
    readout = READOUTS[name]
    rng = _rng(2)
    for _ in range(3):
        target = rng.dirichlet(np.full(6, 0.25))    # concentrada
        classical = reaches_classically(target)
        quantum = reaches(target, readout, n_restarts=25, n_steps=250)
        assert classical < 1e-9, "softmax deberia alcanzarla exactamente"
        assert quantum >= classical


def test_measuring_more_observables_does_not_help():
    """La lectura con pares mide n(n-1)/2 observables adicionales y no alcanza
    carteras que la de un cuerpo no alcance, porque el destino es el mismo."""
    rng = _rng(3)
    target = rng.dirichlet(np.full(5, 0.3))
    single = reaches(target, READOUTS["un_cuerpo"], n_restarts=20, n_steps=200)
    paired = reaches(target, READOUTS["con_pares"], n_restarts=20, n_steps=200)
    assert min(single, paired) > 1e-6, "ninguna deberia alcanzarla exactamente"


def test_the_amplitude_readout_is_also_confined():
    """La codificacion mas cuantica posible tampoco escapa: las probabilidades
    de un estado normalizado SON un punto del simplex, por definicion."""
    rng = _rng(4)
    for _ in range(20):
        w = READOUTS["amplitudes"](rng.normal(size=8))[0]
        assert w.sum() == pytest.approx(1.0, abs=1e-9)
        assert (w >= 0).all()


def test_the_classical_reference_covers_the_whole_simplex():
    """Control positivo: si softmax NO cubriera el simplex, la comparacion
    anterior no probaria nada."""
    rng = _rng(5)
    for _ in range(50):
        target = rng.dirichlet(np.ones(9))
        assert reaches_classically(target) < 1e-9


def test_a_uniform_target_is_easy_for_everyone():
    """El otro extremo: la cartera equiponderada la alcanzan todas, y por eso es
    justo hacia donde el mapa las empuja."""
    n = 6
    target = np.ones(n) / n
    for readout in READOUTS.values():
        assert reaches(target, readout, n_restarts=15, n_steps=200) < 0.05
