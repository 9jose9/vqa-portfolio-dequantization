"""Power analysis. It is checked against simulation, not against itself."""
import numpy as np
import pytest

from vqaudit.power import (minimum_detectable_sharpe, months_required,
                           power_at, summarise)
from vqaudit.sharpe_test import sharpe_difference_se, sharpe_difference_test


def _pair(T=252, edge=0.0, seed=0):
    """Two strategies with common noise and idiosyncratic noise.

    The idiosyncratic noise is essential: without it the two series would be
    identical when `edge` is zero, the standard error would come out exactly zero
    and the whole analysis would degenerate. This is the same limiting case that
    already required `sharpe_difference_test` to be treated explicitly.
    """
    rng = np.random.default_rng(seed)
    common = rng.normal(0.006, 0.035, size=T)
    return (common + edge + rng.normal(0, 0.012, size=T),
            common + rng.normal(0, 0.012, size=T))


def test_a_higher_threshold_needs_a_bigger_effect():
    a, b = _pair()
    nominal = minimum_detectable_sharpe(a, b, threshold=1.645)
    deflated = minimum_detectable_sharpe(a, b, threshold=3.310)
    assert deflated > nominal


def test_more_months_shrink_the_detectable_effect():
    short = minimum_detectable_sharpe(*_pair(T=120), threshold=1.645)
    long = minimum_detectable_sharpe(*_pair(T=1200), threshold=1.645)
    assert long < short


def test_power_is_the_level_when_the_effect_is_zero():
    """With a zero effect, the probability of exceeding the threshold is exactly the
    level of the test. If it were not, the formula would be wrong."""
    assert power_at(0.0, se=0.1, threshold=1.645) == pytest.approx(0.05, abs=1e-3)
    assert power_at(0.0, se=0.1, threshold=3.310) == pytest.approx(
        0.000466, abs=1e-4)


def test_power_grows_with_the_effect():
    values = [power_at(e, se=0.1, threshold=1.645) for e in (0.0, 0.1, 0.3, 0.6)]
    assert all(np.diff(values) > 0)
    assert values[-1] > 0.99


def test_the_minimum_detectable_effect_has_the_declared_power():
    """Cross-check: if exactly the MDE is injected, the power must be the requested
    one."""
    a, b = _pair()
    se = sharpe_difference_se(a, b)
    mde = minimum_detectable_sharpe(a, b, threshold=1.645, power=0.80)
    assert power_at(mde, se, 1.645) == pytest.approx(0.80, abs=1e-6)


def test_the_minimum_detectable_effect_is_recovered_by_simulation():
    """The contrast that makes the number credible.

    An effect of the size of the MDE is injected into simulated series and it is
    checked that the test detects it close to 80% of the time.

    The effect is injected **with the same generating process** with which the
    MDE was computed, and that is the whole substance of the test. Simulating
    `common + shift` against `common` would not do: the two series are identical up
    to a constant, with no idiosyncratic noise, so the difference is deterministic,
    the standard error comes out ten times smaller than the one the MDE was
    computed from, and the power is 1.000 by construction. That would measure the
    MDE against a design that is not its own.

    The assertion on the standard error is there so that this cannot go unnoticed
    again: if the simulation departs from the design, it fails there and says why,
    instead of failing on the power and looking like a problem with the formula.
    """
    base_a, base_b = _pair(T=252)
    se_reference = sharpe_difference_se(base_a, base_b)
    mde = minimum_detectable_sharpe(base_a, base_b, threshold=1.645, power=0.80)
    # A shift of the mean that produces that Sharpe difference.
    shift = mde * base_b.std(ddof=0)

    detections, ses = 0, []
    trials = 300
    for k in range(trials):
        a, b = _pair(T=252, edge=shift, seed=1000 + k)
        # `n_boot=1`: the statistic is the difference divided by the standard error
        # and does not depend on the bootstrap, which only enters `p_bootstrap`.
        # Resampling here would multiply the cost by a hundred without changing
        # what is measured.
        out = sharpe_difference_test(a, b, n_boot=1, seed=k)
        ses.append(out["error_tipico"])
        if out["estadistico"] > 1.645:
            detections += 1

    assert np.mean(ses) == pytest.approx(se_reference, rel=0.10), (
        "the simulation does not reproduce the standard error from which the "
        f"MDE was computed: {np.mean(ses):.6f} versus {se_reference:.6f}")

    rate = detections / trials
    assert 0.72 < rate < 0.88, f"empirical power {rate:.3f}"


def test_months_required_scales_quadratically_with_the_inverse_effect():
    """The standard error goes as 1/sqrt(T), so halving the detectable effect
    quadruples the months required."""
    se, threshold = 0.2, 1.645
    big = months_required(0.4, se, 252, threshold)
    small = months_required(0.2, se, 252, threshold)
    assert small == pytest.approx(4 * big, rel=1e-9)


def test_summary_reports_both_thresholds():
    a, b = _pair(edge=0.0006)
    out = summarise(a, b, {"nominal": 1.645, "deflactado": 3.310})
    assert out["mde_deflactado"] > out["mde_nominal"]
    assert out["potencia_deflactado"] < out["potencia_nominal"]
    assert out["meses"] == 252
