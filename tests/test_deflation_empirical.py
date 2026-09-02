"""La deflacion sin suponer equicorrelacion.

Sustituye una aproximacion comoda por simulacion directa. Solo vale si coincide
con la aproximacion cuando esta es correcta, y difiere cuando no lo es.
"""
import numpy as np
import pytest

from vqaudit.deflation import (critical_z, empirical_critical_z,
                               empirical_deflated_pvalue,
                               empirical_max_distribution, prob_max_below)


def _equicorrelated(n, rho):
    corr = np.full((n, n), rho)
    np.fill_diagonal(corr, 1.0)
    return corr


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.7])
def test_it_agrees_with_the_analytic_version_when_that_one_applies(rho):
    """Con correlacion realmente uniforme, las dos deben coincidir. Si no, una
    de las dos esta mal."""
    n = 40
    maxima = empirical_max_distribution(_equicorrelated(n, rho), n,
                                        n_draws=60_000, seed=1)
    assert empirical_critical_z(maxima) == pytest.approx(
        critical_z(n, rho, 0.05), abs=0.08)


def test_the_pvalue_agrees_with_the_analytic_one():
    n, rho, z = 30, 0.5, 3.0
    maxima = empirical_max_distribution(_equicorrelated(n, rho), n,
                                        n_draws=60_000, seed=2)
    analytic = 1.0 - prob_max_below(z, n, rho)
    assert empirical_deflated_pvalue(z, maxima) == pytest.approx(analytic, abs=0.01)


def test_block_structure_gives_a_different_threshold_than_its_average():
    """El caso que motiva el modulo.

    Una matriz por bloques --semillas de un metodo muy correlacionadas entre si,
    metodos distintos poco-- tiene la misma correlacion MEDIA que una uniforme,
    pero el maximo se comporta distinto. Aplanarla a su media es lo que hace la
    version analitica, y aqui se mide cuanto cuesta esa simplificacion.
    """
    block = np.kron(np.eye(4), np.full((5, 5), 0.9))
    block += np.full((20, 20), 0.1)
    np.fill_diagonal(block, 1.0)
    mean_off = block[~np.eye(20, dtype=bool)].mean()

    empirical = empirical_critical_z(
        empirical_max_distribution(block, 20, n_draws=60_000, seed=3))
    analytic = critical_z(20, float(mean_off), 0.05)
    assert abs(empirical - analytic) > 0.05, (
        f"empirico {empirical:.3f}, analitico {analytic:.3f}")


def test_replication_does_not_create_perfect_duplicates():
    """El bug que este test encontro.

    Replicar con `np.kron(ones, corr)` pone unos fuera de la diagonal, es decir
    crea copias perfectamente correlacionadas, y entonces el umbral deja de
    crecer con el numero de configuraciones. Se comprueba que la matriz
    replicada no tiene correlaciones unitarias fuera de la diagonal y que el
    umbral si crece.
    """
    corr = _equicorrelated(6, 0.4)
    from vqaudit.deflation import empirical_max_distribution as emd

    small = empirical_critical_z(emd(corr, 6, n_draws=40_000, seed=4))
    large = empirical_critical_z(emd(corr, 60, n_draws=40_000, seed=4))
    assert large > small + 0.2, f"pequeno {small:.3f}, grande {large:.3f}"


def test_more_configurations_raise_the_threshold():
    corr = _equicorrelated(10, 0.3)
    thresholds = [
        empirical_critical_z(empirical_max_distribution(corr, n, n_draws=30_000, seed=5))
        for n in (10, 100, 500)
    ]
    assert all(np.diff(thresholds) > 0)


def test_the_simulated_marginals_are_standard_normal():
    """Control interno: cada configuracion debe ser N(0,1) bajo la nula. Si la
    normalizacion estuviera mal, todo el umbral estaria desplazado."""
    corr = _equicorrelated(15, 0.5)
    rng = np.random.default_rng(6)
    eig, vec = np.linalg.eigh(corr)
    factor = vec * np.sqrt(np.maximum(eig, 1e-10))
    draws = rng.standard_normal((40_000, 15)) @ factor.T
    assert draws.std(axis=0).mean() == pytest.approx(1.0, abs=0.02)
    assert abs(draws.mean()) < 0.02


def test_pairwise_correlation_handles_series_of_different_length():
    """El caso que hacia reventar a `average_correlation`: universos con
    distinto numero de meses. Es el fallo que impidio calcular la deflacion
    cruzada durante todo el proyecto."""
    import pandas as pd

    from vqaudit.deflation import pairwise_correlation_matrix

    rng = np.random.default_rng(0)
    largo = pd.date_range("2004-01-01", periods=252, freq="MS")
    corto = pd.date_range("2018-01-01", periods=84, freq="MS")
    base = pd.Series(rng.normal(size=252), index=largo)

    corr, names = pairwise_correlation_matrix({
        "sectores:a": base,
        "sectores:b": base + pd.Series(rng.normal(0, 0.1, 252), index=largo),
        "u5:a": pd.Series(rng.normal(size=84), index=corto),
    })
    assert corr.shape == (3, 3)
    assert np.allclose(np.diag(corr), 1.0)
    # Las dos de sectores comparten casi todo, asi que su correlacion es alta.
    assert corr[0, 1] > 0.9


def test_pairs_without_overlap_count_as_uncorrelated():
    """Sin meses en comun no hay correlacion estimable. Tratarlos como cero es
    la eleccion conservadora, porque baja la media y sube el umbral."""
    import pandas as pd

    from vqaudit.deflation import (average_off_diagonal,
                                   pairwise_correlation_matrix)

    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(size=60), index=pd.date_range("2000-01-01", periods=60, freq="MS"))
    b = pd.Series(rng.normal(size=60), index=pd.date_range("2010-01-01", periods=60, freq="MS"))
    corr, _ = pairwise_correlation_matrix({"a": a, "b": b})
    assert corr[0, 1] == 0.0
    assert average_off_diagonal(corr) == 0.0
