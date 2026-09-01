"""Que hace el ruido de hardware a la lectura, y por que era previsible.

Es la primera pregunta de cualquier revisor con formacion cuantica, y tiene
respuesta antes de simular nada.

Un canal despolarizante de probabilidad `p` sobre un qubit contrae el valor
esperado de cualquier Pauli por un factor constante:

    <Z>  ->  (1 - 4p/3) <Z>

La contraccion es **multiplicativa y uniforme sobre todos los cables**. Y el
mapa de pesos convierte una contraccion uniforme en un desplazamiento hacia la
equiponderada: si todos los `<Z_k>` se multiplican por `lambda`, entonces

    w_k proporcional a (1 - lambda z_k) / 2   ->   1/n  cuando lambda -> 0

De modo que **el ruido no degrada la cartera hacia el azar: la degrada hacia
1/N**. Y esa es la trampa, porque 1/N es una cartera razonable. Un experimento en
hardware ruidoso puede dar resultados aceptables precisamente cuando el circuito
ha dejado de aportar nada.

La prediccion es cuantitativa y contrastable: la fraccion del camino hacia 1/N
debe crecer monotonamente con `p` y tender a uno.
"""
from __future__ import annotations

import numpy as np


def depolarising_contraction(p: float, n_gates: int = 1) -> float:
    """Factor por el que se contrae `<Z>` tras `n_gates` canales de prob. `p`."""
    if not 0.0 <= p <= 0.75:
        raise ValueError("p debe estar en [0, 3/4]")
    return float((1.0 - 4.0 * p / 3.0) ** n_gates)


def noisy_readout(n_qubits: int, n_layers: int, p: float, entangler: str = "chain"):
    """Lectura del circuito con canal despolarizante tras cada rotacion.

    Se simula con `default.mixed`, que propaga la matriz densidad. Es mas caro
    que el simulador de estados, asi que se usa solo para verificar la
    prediccion, no para los backtests completos.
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
    """La forma cerrada de una capa, contraida por el ruido.

    Para el ansatz de una capa, el canal actua sobre cada rotacion antes de la
    cadena, de modo que `<Z_k>` recoge un factor por cada qubit involucrado en
    su cadena, es decir `k` factores:

        <Z_k> = (1 - 4p/3)^k prod_{i<=k} cos(theta_i)

    Que la contraccion crezca con `k` importa: los activos del final de la lista
    se aplanan antes, de modo que el ruido acentua el mismo sesgo que ya tenia
    el mapa.
    """
    theta = np.asarray(theta, dtype=float)
    k = np.arange(1, len(theta) + 1)
    return depolarising_contraction(p) ** k * np.cumprod(np.cos(theta))
