"""From the measured observable to the portfolio weights.

This map is where everything is decided, and it is common to a good part of the
quantum portfolio optimisation literature (Woerner and Egger 2019, and those who
follow it):

    w_i = (1 - <Z_i>) / 2,   normalised to sum to one

It has two properties that the work audits and that are not usually stated:

1. **It depends on the order of the assets.** In any ansatz whose entangling
   layer is not symmetric under permutation of wires --the CNOT chain is not--
   reordering the assets changes the portfolio. A portfolio optimiser whose
   result depends on the alphabetical order of the tickers has a problem, and it
   is testable: `permutation_dispersion`.

2. **It pushes towards equal weighting.** When `<Z_i> -> 0`, all the weights tend
   to 1/2 before normalising, that is, to 1/n afterwards. In the ansatz of the
   paper the cumulative product of cosines decays geometrically, so the assets at
   the end of the chain receive practically identical weights.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9


def expvals_to_weights(expvals: np.ndarray) -> np.ndarray:
    """The map of the audited study, replicated including its order of operations.

    The original sequence is kept --normalise, clip negatives and normalise
    again-- because changing it would change the numbers, and the aim here is to
    reproduce, not to improve.
    """
    w = (1.0 - np.asarray(expvals, dtype=float)) / 2.0
    w = w / (w.sum() + EPS)
    w = np.clip(w, 0.0, None)
    total = w.sum()
    if not np.isfinite(total) or total <= EPS:
        return np.ones(len(w)) / len(w)
    return w / total


def softmax_weights(theta: np.ndarray) -> np.ndarray:
    """Classical parametrisation that covers the WHOLE simplex with n parameters.

    It is the expressivity reference: if the circuit does not reach portfolios
    that this one does not --and it cannot, because this one reaches them all--
    then the quantum advantage cannot be one of representation.
    """
    t = np.asarray(theta, dtype=float)
    e = np.exp(t - t.max())
    return e / e.sum()


def distance_to_equal_weight(w: np.ndarray) -> float:
    """L1 distance to the equal-weight portfolio."""
    n = len(w)
    return float(np.abs(np.asarray(w, dtype=float) - 1.0 / n).sum())


def max_distance_to_equal_weight(n: int) -> float:
    """Upper bound on the previous distance, reached by concentrating everything in
    one asset. It serves to express the distance as a fraction of the range."""
    return 2.0 * (1.0 - 1.0 / n)


def equal_weight_fraction(w: np.ndarray) -> float:
    """What fraction of the way towards the equal-weight portfolio this one covers.

    1.0 is exactly 1/n; 0.0 is total concentration in one asset.
    """
    n = len(w)
    return 1.0 - distance_to_equal_weight(w) / max_distance_to_equal_weight(n)
