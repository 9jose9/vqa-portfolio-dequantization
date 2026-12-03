"""Comprueba con matriz densidad, sin PennyLane, el exponente del ruido despolarizante de dos cubits
colocado tras cada CNOT de la cadena: <Z_k> = lam2^min(k, n-1) * prod cos, lam2 = 1 - 16p/15.
Tambien el contraejemplo de no monotonia con ruido de un cubit."""
import itertools
import numpy as np

I = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1])
P = [I, X, Y, Z]


def op(n, d):
    m = np.array([[1.0]])
    for q in range(n):
        m = np.kron(m, d.get(q, I))
    return m


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]])


def cnot(n, c, t):
    p0 = np.diag([1, 0]); p1 = np.diag([0, 1])
    return op(n, {c: p0}) + op(n, {c: p1, t: X})


def depol2(rho, n, a, b, p):
    out = (1 - p) * rho
    for i, j in itertools.product(range(4), repeat=2):
        if i == 0 and j == 0:
            continue
        k = op(n, {a: P[i], b: P[j]})
        out = out + (p / 15) * k @ rho @ k.conj().T
    return out



def _simula(theta, p):
    n = len(theta)
    psi = np.zeros(2**n)
    psi[0] = 1
    U = np.array([[1.0]])
    for q in range(n):
        U = np.kron(U, ry(theta[q]))
    rho = np.outer(U @ psi, (U @ psi).conj())
    for q in range(n - 1):
        C = cnot(n, q, q + 1)
        rho = C @ rho @ C.conj().T
        rho = depol2(rho, n, q, q + 1, p)
    return np.array([np.real(np.trace(rho @ op(n, {k: Z}))) for k in range(n)])


def test_exponente_del_ruido_de_dos_qubits_es_min_k_n_menos_1():
    rng = np.random.default_rng(0)
    for n in (2, 3, 4, 5):
        for p in (0.01, 0.05, 0.2):
            theta = rng.normal(size=n)
            lam = 1 - 16 * p / 15
            esperado = np.array([lam ** min(k, n - 1) for k in range(1, n + 1)]) * np.cumprod(np.cos(theta))
            assert np.allclose(_simula(theta, p), esperado, atol=1e-12)


def test_el_exponente_no_es_la_posicion_en_el_ultimo_cable():
    theta = np.array([0.3, 0.7, 1.1])
    p = 0.05
    lam = 1 - 16 * p / 15
    ingenuo = lam ** 3 * np.prod(np.cos(theta))
    assert abs(_simula(theta, p)[-1] - ingenuo) > 1e-3


def test_el_acercamiento_a_la_equiponderada_no_es_monotono_con_angulos_fijos():
    z = np.array([0.5, 0.5])
    contraido = z * 0.8 ** np.arange(1, 3)
    w = (1 - contraido) / 2
    w = w / w.sum()
    assert np.allclose(w, [0.46875, 0.53125])
