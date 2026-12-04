"""What hardware noise does to the readout, and why it was predictable.

It is the first question a reader with a quantum background will ask, and it
has an answer before anything is simulated.

A depolarising channel of probability `p` on one qubit contracts the expectation
value of any Pauli by a constant factor:

    <Z>  ->  (1 - 4p/3) <Z>

The contraction is **multiplicative and uniform across all wires**. And the
weight map turns a uniform contraction into a shift towards the equal-weight
portfolio: if all the `<Z_k>` are multiplied by `lambda`, then

    w_k proportional to (1 - lambda z_k) / 2   ->   1/n  when lambda -> 0

So **noise does not degrade the portfolio towards chance: it degrades it
towards 1/N**. And that is the trap, because 1/N is a reasonable portfolio. An
experiment on noisy hardware can give acceptable results precisely when the
circuit has stopped contributing anything.

The prediction is quantitative and testable: the fraction of the way towards
1/N must grow monotonically with `p` and tend to one.
"""
from __future__ import annotations

import numpy as np


def depolarising_contraction(p: float, n_gates: int = 1) -> float:
    """Factor by which `<Z>` contracts after `n_gates` channels of prob. `p`."""
    if not 0.0 <= p <= 0.75:
        raise ValueError("p must lie in [0, 3/4]")
    return float((1.0 - 4.0 * p / 3.0) ** n_gates)


def noisy_readout(n_qubits: int, n_layers: int, p: float, entangler: str = "chain"):
    """Circuit readout with a depolarising channel after each rotation.

    Simulated with `default.mixed`, which propagates the density matrix. It is
    more expensive than the statevector simulator, so it is used only to verify
    the prediction, not for the full backtests.
    """
    import pennylane as qml

    from vqaudit.ansatz import ENTANGLERS

    ent = ENTANGLERS[entangler]
    dev = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(w):
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(w[layer, i], wires=i)
                if p > 0:
                    qml.DepolarizingChannel(p, wires=i)
            ent(n_qubits)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    def readout(theta):
        w = np.asarray(theta, dtype=float).reshape(n_layers, n_qubits)
        return np.array(circuit(w), dtype=float)

    return readout


def contracted_closed_form(theta: np.ndarray, p: float) -> np.ndarray:
    """The one-layer closed form, contracted by noise.

    For the one-layer ansatz, the channel acts on each rotation before the
    chain, so `<Z_k>` picks up one factor for each qubit involved in its chain,
    that is, `k` factors:

        <Z_k> = (1 - 4p/3)^k prod_{i<=k} cos(theta_i)

    That the contraction grows with `k` matters: the assets at the end of the
    list are flattened sooner, so noise accentuates the same bias the map
    already had.
    """
    theta = np.asarray(theta, dtype=float)
    k = np.arange(1, len(theta) + 1)
    return depolarising_contraction(p) ** k * np.cumprod(np.cos(theta))
