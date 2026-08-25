"""Equivalencia circuito / forma cerrada A LO LARGO DE UN BACKTEST COMPLETO."""
import warnings, time, numpy as np, pennylane as qml
warnings.filterwarnings("ignore")
from vqaudit.data import load
from vqaudit.backtest import run_years, summarise
from vqaudit.strategies import vqa_strategy
from vqaudit.ansatz import paper_closed_form

def circuit_readout(theta):
    n = len(theta)
    dev = qml.device("default.qubit", wires=n)
    @qml.qnode(dev)
    def c(w):
        for i in range(n): qml.RY(w[i], wires=i)
        for i in range(n-1): qml.CNOT(wires=[i, i+1])
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]
    return np.array(c(theta), dtype=float)

p = load("u15")
years = [2019, 2020]

t0 = time.time()
closed = run_years(p, years, vqa_strategy(readout=paper_closed_form))
t_closed = time.time() - t0

t0 = time.time()
circ = run_years(p, years, vqa_strategy(readout=circuit_readout))
t_circ = time.time() - t0

wc = np.array([w for r in closed for w in r.weights.values()])
wq = np.array([w for r in circ for w in r.weights.values()])
rc = np.concatenate([r.monthly_returns for r in closed])
rq = np.concatenate([r.monthly_returns for r in circ])

print(f"forma cerrada : {t_closed:6.1f} s")
print(f"circuito real : {t_circ:6.1f} s   ({t_circ/t_closed:.0f}x mas lento)")
print()
print(f"discrepancia maxima en pesos          : {np.abs(wc-wq).max():.3e}")
print(f"discrepancia maxima en retorno mensual: {np.abs(rc-rq).max():.3e}")
print(f"retorno acumulado  cerrada {np.prod(1+rc)-1:+.8f}")
print(f"retorno acumulado  circuito {np.prod(1+rq)-1:+.8f}")
print(f"Sharpe  cerrada {summarise(closed,'c')['sharpe_agregado']:.8f}"
      f"   circuito {summarise(circ,'q')['sharpe_agregado']:.8f}")
