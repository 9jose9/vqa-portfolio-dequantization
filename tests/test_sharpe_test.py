"""The Sharpe test. If it does not have the nominal size, it is useless."""
import numpy as np
import pytest

from vqaudit.sharpe_test import (_hac_covariance, sharpe_difference_se,
                                 sharpe_difference_test)


def _ar1(T, rho, scale, rng, mean=0.0):
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = rho * x[t - 1] + rng.normal(scale=scale)
    return x + mean


def test_no_difference_is_not_detected():
    rng = np.random.default_rng(0)
    common = rng.normal(0.01, 0.04, size=200)
    out = sharpe_difference_test(common, common.copy(), n_boot=400)
    assert out["diferencia"] == pytest.approx(0.0, abs=1e-12)
    assert out["p_bootstrap"] > 0.5


def test_a_large_difference_is_detected():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.04, size=300)
    good = noise + 0.02
    bad = noise - 0.01
    out = sharpe_difference_test(good, bad, n_boot=600)
    assert out["diferencia"] > 0
    assert out["p_bootstrap"] < 0.05


def test_the_standard_error_grows_with_serial_dependence():
    """The reason for using HAC: with serial dependence the naive standard error
    falls short, and the test would over-reject."""
    rng = np.random.default_rng(2)
    iid_a, iid_b = rng.normal(0.01, 0.04, 400), rng.normal(0.008, 0.04, 400)
    ar_a = _ar1(400, 0.6, 0.04, rng, mean=0.01)
    ar_b = _ar1(400, 0.6, 0.04, rng, mean=0.008)
    assert sharpe_difference_se(ar_a, ar_b) > sharpe_difference_se(iid_a, iid_b)


def test_the_hac_covariance_reduces_to_the_sample_one_at_zero_bandwidth():
    rng = np.random.default_rng(3)
    y = rng.normal(size=(120, 3))
    centred = y - y.mean(axis=0)
    np.testing.assert_allclose(_hac_covariance(y, bandwidth=0),
                               centred.T @ centred / len(y), atol=1e-12)


def test_the_hac_covariance_is_symmetric():
    rng = np.random.default_rng(4)
    psi = _hac_covariance(rng.normal(size=(200, 4)), bandwidth=5)
    np.testing.assert_allclose(psi, psi.T, atol=1e-12)


@pytest.mark.slow
def test_the_test_has_roughly_nominal_size_under_the_null():
    """Size study. Without this there is no reason to believe any p-value.

    Two series with the SAME population Sharpe and serial dependence. The
    rejection rate at 5% should be around 5%; up to 12% is admitted because with 150
    observations and 200 repetitions the Monte Carlo error is large.
    """
    rng = np.random.default_rng(7)
    rejections = 0
    trials = 200
    for _ in range(trials):
        a = _ar1(150, 0.3, 0.04, rng, mean=0.01)
        b = _ar1(150, 0.3, 0.04, rng, mean=0.01)
        if sharpe_difference_test(a, b, n_boot=200, seed=int(rng.integers(1e6)))["p_bootstrap"] < 0.05:
            rejections += 1
    rate = rejections / trials
    assert 0.01 < rate < 0.12, f"rejection rate {rate:.3f}"


def test_pairing_is_required():
    with pytest.raises(ValueError):
        sharpe_difference_test(np.zeros(10), np.zeros(11))


def test_the_bootstrap_p_value_can_never_be_zero():
    """With `(extremes + 1) / (valid + 1)` the p-value has a lower bound that
    depends on the number of resamples, and that is correct: a bootstrap of
    200 cannot support a p of 0.001."""
    rng = np.random.default_rng(5)
    a = rng.normal(0.05, 0.01, size=200)
    b = rng.normal(-0.05, 0.01, size=200)
    out = sharpe_difference_test(a, b, n_boot=200)
    assert out["p_bootstrap"] >= 1.0 / 201.0
