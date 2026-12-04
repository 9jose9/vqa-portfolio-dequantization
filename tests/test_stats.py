import numpy as np
import pytest

from vqaudit.stats import (holm_bonferroni, paired_test, sharpe_standard_error,
                           stationary_bootstrap_ci)


def test_paired_test_finds_a_known_difference():
    rng = np.random.default_rng(0)
    base = rng.normal(size=400)
    assert paired_test(base + 0.5, base)["p"] < 1e-6


def test_paired_test_does_not_find_a_difference_that_is_not_there():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=300), rng.normal(size=300)
    assert paired_test(a, b)["p"] > 0.05


def test_pairing_beats_the_unpaired_error_when_series_are_correlated():
    """The reason for pairing: with common noise, the standard error falls a lot."""
    rng = np.random.default_rng(2)
    common = rng.normal(scale=3.0, size=200)
    a, b = common + rng.normal(size=200), common + rng.normal(size=200)
    paired_se = paired_test(a, b)["error_tipico"]
    unpaired_se = np.sqrt(a.var(ddof=1) / 200 + b.var(ddof=1) / 200)
    assert paired_se < unpaired_se / 2


def test_holm_is_stricter_than_no_correction_and_stops_at_the_first_failure():
    out = holm_bonferroni({"a": 0.001, "b": 0.04, "c": 0.20})
    assert out["a"]["rechaza"]
    assert not out["b"]["rechaza"], "0.04 exceeds 0.05/2 = 0.025"
    assert not out["c"]["rechaza"]


def test_holm_thresholds_decrease_with_rank():
    out = holm_bonferroni({f"h{i}": 0.01 * i for i in range(1, 5)})
    thresholds = [out[f"h{i}"]["umbral"] for i in range(1, 5)]
    assert all(np.diff(thresholds) > 0)


def test_bootstrap_ci_covers_the_true_mean():
    rng = np.random.default_rng(3)
    lo, hi = stationary_bootstrap_ci(rng.normal(0.3, 1.0, size=200), n_boot=800)
    assert lo < 0.3 < hi


def test_bootstrap_ci_is_wider_under_autocorrelation():
    """With serial dependence the interval must widen; if not, the resampling
    is destroying the structure it should preserve."""
    rng = np.random.default_rng(4)
    iid = rng.normal(size=300)
    ar = np.zeros(300)
    for t in range(1, 300):
        ar[t] = 0.8 * ar[t - 1] + rng.normal()
    width = lambda x: np.diff(stationary_bootstrap_ci(x, n_boot=600, seed=1))[0]
    assert width(ar) > width(iid)


def test_sharpe_standard_error_is_large_with_twelve_observations():
    """The figure that invalidates the annual Sharpe ratios of the audited study."""
    rng = np.random.default_rng(5)
    se = sharpe_standard_error(rng.normal(0.02, 0.03, size=12))
    assert se > 0.8, f"standard error {se:.2f}"


def test_sharpe_standard_error_shrinks_with_sample_size():
    rng = np.random.default_rng(6)
    long = sharpe_standard_error(rng.normal(0.02, 0.03, size=240))
    short = sharpe_standard_error(rng.normal(0.02, 0.03, size=12))
    assert long < short / 2


def test_holm_by_family_corrects_within_each_family_only():
    """An arm must not be penalised by how many arms there are in ANOTHER
    universe. If it were, the declared family would not be the one applied."""
    from vqaudit.stats import holm_by_family

    solo = holm_by_family({"a": {"x": 0.02, "y": 0.30}})
    acompanado = holm_by_family({
        "a": {"x": 0.02, "y": 0.30},
        "b": {"p": 0.01, "q": 0.01, "r": 0.01, "s": 0.01},
    })
    assert solo["a"]["x"] == acompanado["a"]["x"]


def test_holm_by_family_matches_holm_within_a_family():
    from vqaudit.stats import holm_bonferroni, holm_by_family

    ps = {"x": 0.001, "y": 0.02, "z": 0.4}
    assert holm_by_family({"u": ps})["u"] == holm_bonferroni(ps)


def test_holm_by_family_is_stricter_than_the_raw_pvalue():
    """Sanity check: with four tests, a p of 0.03 no longer passes."""
    from vqaudit.stats import holm_by_family

    out = holm_by_family({"u": {"a": 0.03, "b": 0.2, "c": 0.5, "d": 0.9}})["u"]
    assert out["a"]["p"] == 0.03
    assert not out["a"]["rechaza"]
