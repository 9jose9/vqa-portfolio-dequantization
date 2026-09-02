"""Los optimizadores alternativos, y sobre todo que el presupuesto sea justo."""
import numpy as np
import pytest

from vqaudit.ansatz import classical_cosine, paper_closed_form
from vqaudit.optimise import negative_sharpe, optimise
from vqaudit.optimisers import initial_theta, optimise_with
from vqaudit.weights import expvals_to_weights


def _problem(n=9, seed=0):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.08, 0.04, n)
    a = rng.normal(size=(n, n))
    cov = (a @ a.T) / n * 0.04 + np.eye(n) * 0.01
    return mu, cov


def test_uniform_init_starts_exactly_at_equal_weight():
    """La inicializacion `uniform` es un arranque caliente en el benchmark.

    Con theta = pi/2 el primer coseno es cero, el producto acumulado se anula y
    todos los <Z_k> valen cero, que el mapa lleva a 1/N. Si no fuera exacto, el
    brazo no estaria partiendo de donde se dice que parte.
    """
    n = 9
    theta = initial_theta(n, "uniform", seed=0)
    w = expvals_to_weights(paper_closed_form(theta))
    np.testing.assert_allclose(w, np.ones(n) / n, atol=1e-3)


def test_every_optimiser_respects_its_evaluation_budget():
    """Lo que hace justa la comparacion. Si uno gastara mas evaluaciones que
    otro, la diferencia entre brazos seria de presupuesto y no de mapa."""
    mu, cov = _problem()
    for opt in ("adam", "spsa", "nelder_mead"):
        out = optimise_with(paper_closed_form, 9, mu, cov, optimiser=opt,
                            budget_evals=600, stepsize=0.05)
        assert out.n_evaluations <= 660, f"{opt} gasto {out.n_evaluations}"


def test_adam_at_the_paper_budget_reproduces_the_original_loop():
    """El brazo por defecto tiene que seguir siendo el del articulo.

    Cien pasos con n = 9 son 1 + 100*(2*9+1) = 1901 evaluaciones. Con ese
    presupuesto `optimise_with` debe coincidir con `optimise`.
    """
    mu, cov = _problem()
    a = optimise(paper_closed_form, 9, mu, cov, budget=100, stepsize=0.01, seed=42)
    b = optimise_with(paper_closed_form, 9, mu, cov, optimiser="adam",
                      budget_evals=1901, stepsize=0.01, init="randn", seed=42)
    np.testing.assert_allclose(a.weights, b.weights, atol=1e-10)


def test_more_budget_never_worsens_the_training_cost():
    """Dentro de un optimizador, mas presupuesto no puede empeorar el ajuste EN
    ENTRENAMIENTO. Si lo hiciera, el bucle estaria mal."""
    mu, cov = _problem()
    costs = [
        optimise_with(paper_closed_form, 9, mu, cov, optimiser="adam",
                      budget_evals=b, stepsize=0.01).cost_history.min()
        for b in (400, 2000, 8000)
    ]
    assert costs[1] <= costs[0] + 1e-9
    assert costs[2] <= costs[1] + 1e-9


def test_restarts_split_the_budget_instead_of_multiplying_it():
    """Con reinicios el gasto total no debe crecer: se reparte. Multiplicarlo
    seria darle mas computo al brazo que los use."""
    mu, cov = _problem()
    uno = optimise_with(paper_closed_form, 9, mu, cov, budget_evals=4000, restarts=1)
    ocho = optimise_with(paper_closed_form, 9, mu, cov, budget_evals=4000, restarts=8)
    assert ocho.n_evaluations <= uno.n_evaluations * 1.1


def test_restarts_at_equal_depth_never_worsen_the_training_cost():
    """A igual profundidad por reinicio, reiniciar solo puede ayudar: se elige el
    mejor de varios. Es la propiedad que justifica la opcion."""
    mu, cov = _problem(seed=3)
    uno = optimise_with(paper_closed_form, 9, mu, cov, budget_evals=2000,
                        restarts=1, init="randn", seed=7)
    ocho = optimise_with(paper_closed_form, 9, mu, cov, budget_evals=16000,
                         restarts=8, init="randn", seed=7)   # 2000 por reinicio
    assert ocho.cost_history.min() <= uno.cost_history.min() + 1e-9


def test_splitting_a_fixed_budget_across_restarts_can_make_it_worse():
    """Y a presupuesto TOTAL fijo, reiniciar cambia profundidad por amplitud, lo
    cual puede salir caro.

    Importa dejarlo escrito: los reinicios no son gratis, y una version del
    experimento que se los regalase al circuito sin descontarlos del computo
    estaria comparando a presupuestos distintos. Aqui ocho reinicios de mil
    evaluaciones pierden contra uno de ocho mil.
    """
    mu, cov = _problem(seed=3)
    uno = optimise_with(paper_closed_form, 9, mu, cov, budget_evals=8000,
                        restarts=1, init="randn", seed=7)
    ocho = optimise_with(paper_closed_form, 9, mu, cov, budget_evals=8000,
                         restarts=8, init="randn", seed=7)
    assert ocho.cost_history.min() > uno.cost_history.min()


def test_the_control_gets_exactly_the_same_treatment():
    """El punto entero del experimento: cualquier ajuste que reciba el circuito
    lo recibe su control. Si la firma no lo permitiera, la comparacion estaria
    sesgada por construccion."""
    mu, cov = _problem()
    kw = dict(optimiser="spsa", budget_evals=2000, stepsize=0.1,
              init="small", restarts=4, seed=1)
    circuito = optimise_with(paper_closed_form, 9, mu, cov, **kw)
    control = optimise_with(classical_cosine, 9, mu, cov, **kw)
    assert circuito.n_evaluations == control.n_evaluations


@pytest.mark.parametrize("scheme", ["randn", "small", "uniform"])
def test_initialisations_are_reproducible_and_distinct(scheme):
    a = initial_theta(9, scheme, seed=5)
    b = initial_theta(9, scheme, seed=5)
    np.testing.assert_allclose(a, b)
    otra = initial_theta(9, scheme, seed=6)
    assert not np.allclose(a, otra)


def test_an_unknown_optimiser_fails_loudly():
    mu, cov = _problem()
    with pytest.raises(ValueError):
        optimise_with(paper_closed_form, 9, mu, cov, optimiser="magia")
