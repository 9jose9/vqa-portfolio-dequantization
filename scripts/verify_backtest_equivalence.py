"""Circuit / closed-form equivalence ACROSS A WHOLE BACKTEST."""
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

print(f"closed form    : {t_closed:6.1f} s")
print(f"actual circuit : {t_circ:6.1f} s   ({t_circ/t_closed:.0f}x slower)")
print()
print(f"maximum discrepancy in weights        : {np.abs(wc-wq).max():.3e}")
print(f"maximum discrepancy in monthly return: {np.abs(rc-rq).max():.3e}")
print(f"cumulative return  closed form {np.prod(1+rc)-1:+.8f}")
print(f"cumulative return  circuit     {np.prod(1+rq)-1:+.8f}")
print(f"Sharpe  closed form {summarise(closed,'c')['aggregate_sharpe']:.8f}"
      f"   circuit {summarise(circ,'q')['aggregate_sharpe']:.8f}")
