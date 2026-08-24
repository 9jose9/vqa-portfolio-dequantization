"""Los circuitos variacionales, y las formas cerradas clasicas que los replican.

Este modulo contiene el nucleo analitico del trabajo. La afirmacion que sostiene
todo lo demas es estructural y no depende de ningun dato:

**Un VQC con lectura por qubit define una aplicacion de los parametros al
simplex, y nada mas.** Sea cual sea el ansatz, se miden n numeros
`<Z_i> in [-1, 1]`, que un mapa fijo lleva a un punto del simplex de n-1
dimensiones. El simplex se parametriza por completo con n-1 numeros reales. Por
tanto **no puede existir ventaja de expresividad**: cualquier cartera alcanzable
por el circuito lo es tambien por una parametrizacion clasica con el mismo
numero de grados de libertad. Si hay ventaja, solo puede venir del sesgo
inductivo o de la dinamica de optimizacion, no de lo que el modelo es capaz de
representar.

Para el ansatz concreto del articulo auditado, la reduccion es todavia mas
fuerte: hay forma cerrada elemental. El circuito es una capa `RY(theta_i)` sobre
`|0>` seguida de la CADENA `CNOT(0,1), CNOT(1,2), ...`. En imagen de Heisenberg,
propagando el observable hacia atras por la cadena,

    Z_k --CNOT(k-1,k)--> Z_{k-1} Z_k --...--> Z_0 Z_1 ... Z_k

y como el estado tras las rotaciones es un producto, el valor esperado
factoriza:

    <Z_k> = prod_{i<=k} cos(theta_i)

Un producto acumulado de cosenos. `tests/test_ansatz.py` lo comprueba contra el
simulador hasta n = 15.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pennylane as qml

Entangler = Callable[[int], None]


# --------------------------------------------------------- el ansatz auditado

def paper_circuit_expvals(theta: np.ndarray) -> np.ndarray:
    """`<Z_i>` del circuito tal cual aparece en el cuaderno auditado.

    Una capa de rotaciones RY y una cadena de CNOTs entre cables adyacentes.
    Se simula de verdad; es la referencia contra la que se valida la forma
    cerrada.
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
    """La misma cantidad sin simular nada: producto acumulado de cosenos.

    Tres operaciones de numpy reproducen un circuito de quince qubits con error
    del orden de 1e-15, y unas cien veces mas rapido.
    """
    return np.cumprod(np.cos(np.asarray(theta, dtype=float)))


# ------------------------------------------------- ansatze mas expresivos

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
    """Sin entrelazamiento. El control que aisla su contribucion."""
    return None


ENTANGLERS: dict[str, Entangler] = {
    "chain": chain, "ring": ring, "full": full, "none": none,
}


def layered_expvals(
    theta: np.ndarray, n_qubits: int, n_layers: int, entangler: str = "chain"
) -> np.ndarray:
    """Ansatz por capas al estilo `RealAmplitudes` / `TwoLocal`.

    `theta` tiene `n_layers * n_qubits` componentes: una rotacion RY por qubit y
    por capa, con una capa de entrelazamiento entre medias. Con `n_layers=1` y
    `entangler='chain'` se recupera exactamente el ansatz del articulo.

    Existe para responder la objecion evidente: la forma cerrada vale para el
    circuito auditado, pero un ansatz mas profundo podria escapar de ella. Aqui
    se puede comprobar si escapar de la forma cerrada sirve de algo.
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


# ------------------------------------------------------ controles clasicos

def classical_cosine(theta: np.ndarray) -> np.ndarray:
    """Control con la MISMA forma funcional pero sin cadena: `cos(theta_i)`.

    Aisla que aporta la cadena de CNOTs, que es lo unico que distingue al
    circuito auditado de n rotaciones independientes.
    """
    return np.cos(np.asarray(theta, dtype=float))


def classical_tanh(theta: np.ndarray) -> np.ndarray:
    """Control con distinta forma funcional y el mismo numero de parametros.

    Cubre el simplex igual de bien. Si el VQA gana a esto, la ventaja esta en la
    forma concreta del mapa, no en que sea cuantico.
    """
    return np.tanh(np.asarray(theta, dtype=float))
