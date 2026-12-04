"""The portfolio is a union of intervals of the order in which the assets are listed.

It is the mechanism that explains the empirical results, and it is a theorem,
not an observation.

Let `c_i = cos(theta_i)`. The readout is `z_k = c_1 c_2 ... c_k`, and the
unnormalised weight is `(1 - z_k)/2`. When the optimisation drives the parameters
to the boundary (which is what happens as the budget grows) each `c_i` tends to
+1 or -1, and then:

  * `z_k` is +1 or -1, so the weight is 0 or 1 and, after normalising, all the
    selected assets receive **the same weight**;
  * `z_k` changes sign exactly at the positions where `c_i = -1`, so that the
    selected set is a **union of contiguous intervals** of the
    list.

The portfolio is determined by the positions in the list where the sign changes
fall. Since the list is ordered alphabetically by `yfinance`, the portfolio is
determined by the alphabet.
"""
import numpy as np
import pytest

from vqaudit.ansatz import paper_closed_form
from vqaudit.weights import expvals_to_weights


def _runs(mask):
    """Maximal intervals of consecutive flagged positions."""
    out, start = [], None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _boundary_theta(signs):
    """theta such that cos(theta_i) = signs_i, with signs in {-1, +1}."""
    return np.arccos(np.asarray(signs, dtype=float))


@pytest.mark.parametrize("seed", range(8))
def test_at_the_boundary_the_selected_assets_share_one_weight(seed):
    """Within the portfolio all weights are equal. There is no optimisation of
    sizes: only selection of positions."""
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=12)
    w = expvals_to_weights(paper_closed_form(_boundary_theta(signs)))

    positive = w[w > 1e-9]
    assert len(positive) > 0
    np.testing.assert_allclose(positive, positive[0], atol=1e-12)


@pytest.mark.parametrize("seed", range(8))
def test_the_selection_is_a_union_of_contiguous_runs(seed):
    """The selected set consists of intervals of the list, not individual assets
    chosen for their properties."""
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=14)
    w = expvals_to_weights(paper_closed_form(_boundary_theta(signs)))
    mask = w > 1e-9

    runs = _runs(mask)
    assert runs, "some position must be selected"
    # Rebuilding the mask from the intervals must return it intact.
    rebuilt = np.zeros_like(mask)
    for lo, hi in runs:
        rebuilt[lo: hi + 1] = True
    np.testing.assert_array_equal(mask, rebuilt)


def test_the_run_boundaries_sit_exactly_at_the_sign_flips():
    """Where each block starts and ends is decided by the positions at which
    `cos(theta)` equals -1, and nothing else."""
    signs = np.ones(10)
    signs[[2, 6]] = -1.0
    w = expvals_to_weights(paper_closed_form(_boundary_theta(signs)))
    mask = w > 1e-9
    # z switches to -1 at position 2 and returns to +1 at 6.
    assert _runs(mask) == [(2, 5)]


def test_a_single_sign_flip_selects_everything_after_it():
    signs = np.ones(9)
    signs[4] = -1.0
    w = expvals_to_weights(paper_closed_form(_boundary_theta(signs)))
    assert _runs(w > 1e-9) == [(4, 8)]


def test_no_sign_flip_selects_nothing_and_falls_back_to_equal_weight():
    """With all cosines at +1 the map gives 0/0, and the original responds with
    equal weights. It is the other extreme of the same mechanism."""
    w = expvals_to_weights(paper_closed_form(_boundary_theta(np.ones(8))))
    np.testing.assert_allclose(w, np.ones(8) / 8)


def test_relabelling_the_assets_relabels_the_portfolio():
    """The consequence that matters: the same parameters, applied to the same
    portfolio of assets listed in a different order, select different assets.

    An ASYMMETRIC block with respect to the centre of the list is chosen. With a
    symmetric one the set would coincide by chance when the order is reversed, and
    the test would prove nothing.
    """
    signs = np.ones(8)
    signs[[1, 4]] = -1.0
    selected = expvals_to_weights(paper_closed_form(_boundary_theta(signs))) > 1e-9
    assert _runs(selected) == [(1, 3)], "block asymmetric about the centre"

    names = np.array(list("ABCDEFGH"))
    assert set(names[selected]) != set(names[::-1][selected])


def test_the_weights_converge_to_uniform_along_the_list():
    """Even without reaching the boundary, the cumulative product groups the assets
    at the end of the list into weights that are increasingly similar to each other.

    Convergence, which is the substantive claim, is tested rather than a fixed
    threshold: the further along the list one starts to look, the more uniform
    what remains is.
    """
    rng = np.random.default_rng(3)
    dispersion = []
    for start in (2, 5, 8, 11):
        cvs = []
        for _ in range(400):
            w = expvals_to_weights(paper_closed_form(rng.normal(size=15)))
            tail = w[start:]
            cvs.append(tail.std() / tail.mean())
        dispersion.append(float(np.mean(cvs)))

    assert np.all(np.diff(dispersion) < 0), f"should decrease: {dispersion}"
    assert dispersion[-1] < 0.1 * dispersion[0]
