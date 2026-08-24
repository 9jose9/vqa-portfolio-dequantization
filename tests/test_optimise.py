"""El optimizador, y la medida de cuanto trabajo hace realmente."""
import numpy as np
import pytest

from vqaudit.ansatz import classical_tanh, paper_closed_form
from vqaudit.baselines import annual_moments, max_sharpe
from vqaudit.optimise import negative_sharpe, optimise
from vqaudit.weights import equal_weight_fraction, expvals_to_weights


def _problem(n_assets=8, seed=0):
    rng = np.random.default_rng(seed)
    factor = rng.normal(scale=0.01, size=(900, 1))
    rets = 0.5 * factor + rng.normal(scale=0.009, size=(900, n_assets))
    rets += np.linspace(-2e-4, 4e-4, n_assets)
    return rets, *annual_moments(rets, shrink=False)


def test_optimisation_reduces_the_cost():
    _, mu, cov = _problem()
    res = optimise(paper_closed_form, 8, mu, cov, budget=100)
    assert res.final_cost < res.initial_cost
    assert res.improvement > 0


def test_the_paper_budget_stops_short_of_the_classical_optimum():
    """Con el presupuesto del articulo el optimizador no llega al optimo.

    No se afirma que apenas se mueva: en un problema sintetico bien
    condicionado recupera buena parte del camino. Lo que si es cierto, y es lo
    que importa, es que se detiene antes, y que la cartera que entrega sigue
    mucho mas cerca de la equiponderada que la solucion de Markowitz.
    """
    rets, mu, cov = _problem()
    res = optimise(paper_closed_form, 8, mu, cov, budget=100, stepsize=0.01)

    optimum, _ = max_sharpe(rets, shrink=False)
    best = negative_sharpe(optimum, mu, cov)
    recovered = (res.initial_cost - res.final_cost) / (res.initial_cost - best)
    assert 0.0 < recovered < 1.0, f"recuperado {recovered:.3f} del camino al optimo"
    assert equal_weight_fraction(res.weights) > equal_weight_fraction(optimum)


def test_the_map_can_reach_the_corners_in_principle():
    """La limitacion NO es de expresividad, y conviene dejarlo escrito.

    Con c_i = cos(theta_i), la lectura es z_k = c_1 ... c_k. Eligiendo
    c_j = 1 para j < k, c_k = c_{k+1} = -1 y c_j = 1 despues, se obtiene
    z_k = -1 y z_j = 1 en el resto, es decir concentracion total en el activo k.
    El mapa alcanza los vertices del simplex; lo que no hace es llegar a ellos
    por descenso de gradiente desde una inicializacion aleatoria. La afirmacion
    del trabajo es sobre dinamica de optimizacion, no sobre representabilidad.
    """
    n, target = 6, 2
    cos_values = np.ones(n)
    cos_values[target] = -1.0
    cos_values[target + 1] = -1.0
    theta = np.arccos(cos_values)

    w = expvals_to_weights(paper_closed_form(theta))
    assert w[target] == pytest.approx(1.0, abs=1e-9)
    assert equal_weight_fraction(w) == pytest.approx(0.0, abs=1e-9)


def test_more_budget_gets_closer_to_the_classical_optimum():
    """La prediccion falsable del trabajo.

    Si la ventaja del VQA proviene de infra-optimizacion, aumentar el
    presupuesto debe acercarlo monotonamente al optimo de Markowitz, que es
    justo la solucion concentrada de la que decia distinguirse.
    """
    _, mu, cov = _problem()
    costs = [
        optimise(paper_closed_form, 8, mu, cov, budget=b).final_cost
        for b in (25, 100, 400, 1600)
    ]
    assert np.all(np.diff(costs) <= 1e-9), f"el coste deberia bajar: {costs}"
    assert costs[-1] < costs[0]


def test_more_budget_moves_away_from_equal_weight():
    """La otra cara: la diversificacion se deshace al optimizar de verdad, lo
    que confirma que no era una propiedad buscada sino un punto de partida."""
    _, mu, cov = _problem()
    low = optimise(paper_closed_form, 8, mu, cov, budget=25)
    high = optimise(paper_closed_form, 8, mu, cov, budget=1600)
    assert equal_weight_fraction(high.weights) < equal_weight_fraction(low.weights)


def test_the_same_seed_gives_the_same_starting_point():
    """El original fija la semilla DENTRO de la funcion, asi que cada
    rebalanceo mensual arranca del mismo sitio. De ahi el turnover bajo."""
    _, mu, cov = _problem()
    a = optimise(paper_closed_form, 8, mu, cov, budget=0, seed=42)
    b = optimise(paper_closed_form, 8, mu, cov, budget=0, seed=42)
    np.testing.assert_allclose(a.weights, b.weights)
    c = optimise(paper_closed_form, 8, mu, cov, budget=0, seed=43)
    assert not np.allclose(a.weights, c.weights)


def test_a_classical_readout_runs_through_the_same_loop():
    """Los controles clasicos comparten optimizador, gradiente y presupuesto.
    Si no lo hicieran, cualquier diferencia seria de metodo y no de mapa."""
    _, mu, cov = _problem()
    q = optimise(paper_closed_form, 8, mu, cov, budget=50)
    c = optimise(classical_tanh, 8, mu, cov, budget=50)
    assert q.n_evaluations == c.n_evaluations
    assert c.final_cost < c.initial_cost


def test_zero_budget_returns_the_initialisation():
    _, mu, cov = _problem()
    res = optimise(paper_closed_form, 8, mu, cov, budget=0)
    assert len(res.cost_history) == 1
    theta0 = np.random.RandomState(42).randn(8)
    np.testing.assert_allclose(res.weights, expvals_to_weights(paper_closed_form(theta0)))
