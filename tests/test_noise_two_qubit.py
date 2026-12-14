"""Check with a density matrix, without PennyLane, the exponent of the two-qubit
depolarising noise placed after each CNOT of the chain:
<Z_k> = lam2^min(k, n-1) * prod cos, lam2 = 1 - 16p/15.
Also the counterexample showing non-monotonicity with one-qubit noise."""
import itertools
import numpy as np

ID = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
P = [ID, X, Y, Z]


def op(n, d):
    m = np.array([[1.0]])
    for q in range(n):
        m = np.kron(m, d.get(q, ID))
    return m


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]])


def cnot(n, c, t):
    p0 = np.diag([1, 0])
    p1 = np.diag([0, 1])
    return op(n, {c: p0}) + op(n, {c: p1, t: X})


def depol2(rho, n, a, b, p):
    out = (1 - p) * rho
    for i, j in itertools.product(range(4), repeat=2):
        if i == 0 and j == 0:
            continue
        k = op(n, {a: P[i], b: P[j]})
        out = out + (p / 15) * k @ rho @ k.conj().T
    return out



def _simulate(theta, p):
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


def test_two_qubit_noise_exponent_is_min_k_n_minus_1():
    rng = np.random.default_rng(0)
    for n in (2, 3, 4, 5):
        for p in (0.01, 0.05, 0.2):
            theta = rng.normal(size=n)
            lam = 1 - 16 * p / 15
            expected = np.array([lam ** min(k, n - 1) for k in range(1, n + 1)]) * np.cumprod(np.cos(theta))
            assert np.allclose(_simulate(theta, p), expected, atol=1e-12)


def test_the_exponent_is_not_the_position_on_the_last_wire():
    theta = np.array([0.3, 0.7, 1.1])
    p = 0.05
    lam = 1 - 16 * p / 15
    naive = lam ** 3 * np.prod(np.cos(theta))
    assert abs(_simulate(theta, p)[-1] - naive) > 1e-3


def test_the_approach_to_equal_weight_is_not_monotonic_with_fixed_angles():
    z = np.array([0.5, 0.5])
    contracted = z * 0.8 ** np.arange(1, 3)
    w = (1 - contracted) / 2
    w = w / w.sum()
    assert np.allclose(w, [0.46875, 0.53125])
