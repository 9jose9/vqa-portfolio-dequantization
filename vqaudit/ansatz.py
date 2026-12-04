"""Variational circuits, and the classical closed forms that replicate them.

This module holds the analytical core of the work. The claim on which
everything else rests is structural and depends on no data:

**A VQC with per-qubit readout defines a map from the parameters to the
simplex, and nothing more.** Whatever the ansatz, n numbers
`<Z_i> in [-1, 1]` are measured, and a fixed map takes them to a point of the
(n-1)-dimensional simplex. The simplex is fully parametrised by n-1 real
numbers. Therefore **there can be no expressivity advantage**: any portfolio
reachable by the circuit is also reachable by a classical parametrisation with
the same number of degrees of freedom. If there is an advantage, it can only
come from the inductive bias or from the optimisation dynamics, not from what
the model is able to represent.

For the specific ansatz of the audited study, the reduction is stronger still:
there is an elementary closed form. The circuit is a layer `RY(theta_i)` on
`|0>` followed by the CHAIN `CNOT(0,1), CNOT(1,2), ...`. In the Heisenberg
picture, propagating the observable backwards through the chain,

    Z_k --CNOT(k-1,k)--> Z_{k-1} Z_k --...--> Z_0 Z_1 ... Z_k

and since the state after the rotations is a product state, the expectation
value factorises:

    <Z_k> = prod_{i<=k} cos(theta_i)

A cumulative product of cosines. `tests/test_ansatz.py` checks it against the
simulator up to n = 15.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pennylane as qml

Entangler = Callable[[int], None]


# --------------------------------------------------------- the audited ansatz

def paper_circuit_expvals(theta: np.ndarray) -> np.ndarray:
    """`<Z_i>` of the circuit exactly as it appears in the audited notebook.

    One layer of RY rotations and a chain of CNOTs between adjacent wires.
    It is genuinely simulated; this is the reference against which the closed
    form is validated.
    """
    theta = np.asarray(theta, dtype=float)
    n = len(theta)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit(w):
        for i in range(n):
            qml.RY(w[i], wires=i)
        for i in range(n - 1):
            qml.CNOT(wires=[i, i + 1])
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    return np.array(circuit(theta), dtype=float)


def paper_closed_form(theta: np.ndarray) -> np.ndarray:
    """The same quantity without simulating anything: cumulative product of cosines.

    Three numpy operations reproduce a fifteen-qubit circuit with an error of
    the order of 1e-15, and roughly a hundred times faster.
    """
    return np.cumprod(np.cos(np.asarray(theta, dtype=float)))


# ------------------------------------------------ more expressive ansatze

def chain(n: int) -> None:
    for i in range(n - 1):
        qml.CNOT(wires=[i, i + 1])


def ring(n: int) -> None:
    for i in range(n):
        qml.CNOT(wires=[i, (i + 1) % n])


def full(n: int) -> None:
    for i in range(n):
        for j in range(i + 1, n):
            qml.CNOT(wires=[i, j])


def none(n: int) -> None:
    """No entanglement. The control that isolates its contribution."""
    return None


ENTANGLERS: dict[str, Entangler] = {
    "chain": chain, "ring": ring, "full": full, "none": none,
}


def layered_expvals(
    theta: np.ndarray, n_qubits: int, n_layers: int, entangler: str = "chain"
) -> np.ndarray:
    """Layered ansatz in the style of `RealAmplitudes` / `TwoLocal`.

    `theta` has `n_layers * n_qubits` components: one RY rotation per qubit and
    per layer, with an entangling layer in between. With `n_layers=1` and
    `entangler='chain'` the ansatz of the paper is recovered exactly.

    It exists to answer the obvious objection: the closed form holds for the
    audited circuit, but a deeper ansatz might escape it. Here one can check
    whether escaping the closed form achieves anything.
    """
    theta = np.asarray(theta, dtype=float).reshape(n_layers, n_qubits)
    ent = ENTANGLERS[entangler]
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(w):
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(w[layer, i], wires=i)
            ent(n_qubits)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return np.array(circuit(theta), dtype=float)


def n_params(n_qubits: int, n_layers: int) -> int:
    return n_qubits * n_layers


# ------------------------------------------------------ classical controls

def classical_cosine(theta: np.ndarray) -> np.ndarray:
    """Control with the SAME functional form but no chain: `cos(theta_i)`.

    Isolates what the CNOT chain contributes, which is the only thing that
    distinguishes the audited circuit from n independent rotations.
    """
    return np.cos(np.asarray(theta, dtype=float))


def classical_tanh(theta: np.ndarray) -> np.ndarray:
    """Control with a different functional form and the same number of parameters.

    It covers the simplex equally well. If the VQA beats this, the advantage lies
    in the specific form of the map, not in its being quantum.
    """
    return np.tanh(np.asarray(theta, dtype=float))
