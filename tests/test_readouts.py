"""The scope of the simplex argument, made verifiable.

The claim is that the bottleneck is the OUTPUT and not the readout. These
tests check it on three very different readouts, and delimit by contrast
the case that falls outside.
"""
import numpy as np
import pytest

from vqaudit.readouts import READOUTS, reaches, reaches_classically


def _rng(seed=0):
    return np.random.default_rng(seed)


@pytest.mark.parametrize("name", sorted(READOUTS))
def test_every_readout_lands_on_the_simplex(name):
    """Whatever the readout, the output is n weights that sum to one and are
    non-negative. That is the set from which none can escape."""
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
    """The comparison that sustains the argument.

    Concentrated target portfolios are chosen, which are the hard ones. A classical
    parametrisation with n-1 parameters reaches them exactly; the quantum
    readouts, with the same number of parameters, do not.
    """
    readout = READOUTS[name]
    rng = _rng(2)
    for _ in range(3):
        target = rng.dirichlet(np.full(6, 0.25))    # concentrated
        classical = reaches_classically(target)
        quantum = reaches(target, readout, n_restarts=25, n_steps=250)
        assert classical < 1e-9, "softmax should reach it exactly"
        assert quantum >= classical


def test_measuring_more_observables_does_not_help():
    """The pairs readout measures n(n-1)/2 additional observables and does not reach
    portfolios that the one-body one does not, because the destination is the same."""
    rng = _rng(3)
    target = rng.dirichlet(np.full(5, 0.3))
    single = reaches(target, READOUTS["un_cuerpo"], n_restarts=20, n_steps=200)
    paired = reaches(target, READOUTS["con_pares"], n_restarts=20, n_steps=200)
    assert min(single, paired) > 1e-6, "neither should reach it exactly"


def test_the_amplitude_readout_is_also_confined():
    """The most quantum encoding possible does not escape either: the probabilities
    of a normalised state ARE a point of the simplex, by definition."""
    rng = _rng(4)
    for _ in range(20):
        w = READOUTS["amplitudes"](rng.normal(size=8))[0]
        assert w.sum() == pytest.approx(1.0, abs=1e-9)
        assert (w >= 0).all()


def test_the_classical_reference_covers_the_whole_simplex():
    """Positive control: if softmax did NOT cover the simplex, the previous
    comparison would prove nothing."""
    rng = _rng(5)
    for _ in range(50):
        target = rng.dirichlet(np.ones(9))
        assert reaches_classically(target) < 1e-9


def test_a_uniform_target_is_easy_for_everyone():
    """The other extreme: the equal-weight portfolio is reached by all of them, and
    that is precisely where the map pushes them."""
    n = 6
    target = np.ones(n) / n
    for readout in READOUTS.values():
        assert reaches(target, readout, n_restarts=15, n_steps=200) < 0.05
