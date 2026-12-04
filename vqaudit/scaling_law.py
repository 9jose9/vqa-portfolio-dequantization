"""How the bias towards 1/N grows with the number of assets.

It is a property of the **readout map**, not of the data, so it can be derived
and no backtest is needed to establish it.

With independent `theta_i ~ N(0, sigma^2)`, the expected value of a cosine is

    E[cos theta] = exp(-sigma^2 / 2)

--the characteristic function of the normal evaluated at 1--, and since the
readout is a product of independent cosines,

    E[<Z_k>] = exp(-sigma^2 / 2)^k = exp(-k sigma^2 / 2)

It decays **exponentially** with position in the chain. And the weight map sends
`<Z_k> -> 0` to uniform weight, so the more assets there are, the larger the
fraction of them that falls in the saturated tail and the more the portfolio
resembles 1/N.

Two testable consequences, neither needing market data:

  1. The fraction of the way to 1/N **grows monotonically with n** and tends to 1.
  2. The initialisation scale governs it: small `sigma` saturates sooner, large
     `sigma` later. The characteristic length is `2 / sigma^2`.

The second matters because `sigma = 1` is not a justified choice anywhere: it is
the default value of `randn`.
"""
from __future__ import annotations

import numpy as np

from vqaudit.fast import closed_form_batch, weights_batch


def expected_expval(k: int, sigma: float = 1.0) -> float:
    """`E[<Z_k>] = exp(-k sigma^2 / 2)`, with k counting from one."""
    return float(np.exp(-k * sigma**2 / 2.0))


def saturation_length(sigma: float = 1.0) -> float:
    """Position at which `E[<Z_k>]` falls to `1/e`. It is `2 / sigma^2`."""
    return 2.0 / sigma**2


def equal_weight_fraction_batch(weights: np.ndarray) -> np.ndarray:
    """Fraction of the way to 1/n, by rows. 1 is exactly 1/n."""
    n = weights.shape[1]
    l1 = np.abs(weights - 1.0 / n).sum(axis=1)
    return 1.0 - l1 / (2.0 * (1.0 - 1.0 / n))


def measure(n: int, sigma: float = 1.0, n_draws: int = 4000, seed: int = 0) -> dict:
    """Simulates the initialisation and measures where the portfolio lands."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(scale=sigma, size=(n_draws, n))
    weights = weights_batch(closed_form_batch(theta))
    fractions = equal_weight_fraction_batch(weights)
    z = closed_form_batch(theta)
    # Both means are reported, not one. The SIGNED one is what the derivation
    # predicts, `exp(-k sigma^2 / 2)`. The ABSOLUTE one is larger --the cosine
    # changes sign, so E[|prod|] > |E[prod]|-- and it is the one that governs how
    # far a given weight moves away from zero. Confusing them makes the check
    # against the theory fail for a reason that is not a model error.
    return {
        "n": n,
        "sigma": sigma,
        "fraccion_media": float(fractions.mean()),
        "fraccion_sd": float(fractions.std(ddof=1)),
        "expval_ultimo_firmado": float(z.mean(axis=0)[-1]),
        "expval_ultimo_absoluto": float(np.abs(z).mean(axis=0)[-1]),
        "expval_ultimo_teorico": expected_expval(n, sigma),
    }


def curve(ns, sigma: float = 1.0, **kw) -> list[dict]:
    return [measure(n, sigma, **kw) for n in ns]
