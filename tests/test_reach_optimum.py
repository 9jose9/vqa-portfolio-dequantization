"""El optimo sobre el conjunto alcanzable, contrastado con datos sinteticos.

Ninguno de estos tests toca los datos del articulo: el experimento sobre las
ventanas reales esta pre-especificado en PRESPECIFICATION_REACHABLE_OPTIMUM.md y
se lanza con scripts/run_reachable_optimum.py.
"""
import numpy as np
import pytest
from scipy.optimize import minimize

from vqaudit.ansatz import paper_closed_form
from vqaudit.optimise import negative_sharpe
from vqaudit.reach import is_reachable
from vqaudit.reach_optimum import angulos_de, optimo_alcanzable, optimo_simplex
from vqaudit.weights import expvals_to_weights


def _problema(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    cov = a @ a.T / n + 0.05 * np.eye(n)
    mu = rng.normal(0.08, 0.10, size=n)
    mu[rng.integers(n)] = abs(mu).max() + 0.01      # al menos un activo con mu > 0
    return mu, cov


def _mejor_por_busqueda(mu, cov, n, reinicios=40):
    mejor = np.inf
    for s in range(reinicios):
        t0 = np.random.default_rng(s).normal(size=n)
        res = minimize(lambda t: negative_sharpe(expvals_to_weights(paper_closed_form(t)), mu, cov),
                       t0, method="Nelder-Mead",
                       options={"maxiter": 20000, "fatol": 1e-13, "xatol": 1e-11})
        mejor = min(mejor, res.fun)
    return mejor


@pytest.mark.parametrize("n,seed", [(2, 0), (3, 1), (3, 2), (4, 3), (4, 4)])
def test_ninguna_busqueda_mejora_el_optimo_alcanzable(n, seed):
    mu, cov = _problema(n, seed)
    cert = optimo_alcanzable(mu, cov)
    busqueda = _mejor_por_busqueda(mu, cov, n)
    # la busqueda nunca puede bajar del minimo global, y con 40 reinicios en
    # dimension <= 4 lo encuentra
    assert busqueda >= cert.coste - 1e-6
    assert busqueda == pytest.approx(cert.coste, abs=1e-5)


@pytest.mark.parametrize("n,seed", [(3, 5), (4, 6), (5, 7)])
def test_el_optimo_alcanzable_no_mejora_al_del_simplex(n, seed):
    mu, cov = _problema(n, seed)
    assert optimo_alcanzable(mu, cov).coste >= optimo_simplex(mu, cov).coste - 1e-7


@pytest.mark.parametrize("n,seed", [(3, 8), (4, 9), (5, 10)])
def test_los_angulos_devueltos_realizan_el_optimo(n, seed):
    mu, cov = _problema(n, seed)
    cert = optimo_alcanzable(mu, cov)
    w = expvals_to_weights(paper_closed_form(cert.theta))
    assert np.allclose(w, cert.pesos, atol=1e-12)
    assert negative_sharpe(w, mu, cov) == pytest.approx(cert.coste, abs=1e-12)


def test_si_el_optimo_del_simplex_es_un_vertice_los_dos_coinciden():
    n = 4
    cov = np.eye(n) * 0.04 + 0.03          # correlacion alta: no compensa diversificar
    mu = np.array([-0.05, 0.30, -0.02, -0.04])
    simplex = optimo_simplex(mu, cov)
    assert simplex.pesos.argmax() == 1 and simplex.pesos[1] > 1 - 1e-6
    assert is_reachable(np.eye(n)[1])
    assert optimo_alcanzable(mu, cov).coste == pytest.approx(simplex.coste, abs=1e-7)


def test_los_angulos_reconstruyen_la_lectura():
    z = np.array([0.9, -0.6, 0.6, 0.0, 0.0])
    assert np.allclose(paper_closed_form(angulos_de(z)), z, atol=1e-12)
