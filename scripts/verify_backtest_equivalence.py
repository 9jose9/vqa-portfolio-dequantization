"""Circuit against closed form along a whole backtest.

Two years of the 15-asset universe are run twice with the optimiser in the
loop: once reading the weights from the closed form and once from a simulated
circuit. The script prints the largest discrepancy in weights and in monthly
returns, which is what licenses the use of the closed form elsewhere.

It writes `results/verification_backtest.json` and needs the price data.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pennylane as qml

from vqaudit.ansatz import paper_closed_form
from vqaudit.backtest import run_years, summarise
from vqaudit.data import load
from vqaudit.paths import RESULTS_DIR, quiet_third_party_warnings
from vqaudit.strategies import vqa_strategy

quiet_third_party_warnings()


def circuit_readout(theta):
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


def main():
    argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    prices = load("u15")
    years = [2019, 2020]

    t0 = time.time()
    closed = run_years(prices, years, vqa_strategy(readout=paper_closed_form))
    t_closed = time.time() - t0

    t0 = time.time()
    circ = run_years(prices, years, vqa_strategy(readout=circuit_readout))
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
    record = {
        "universe": "u15",
        "years": years,
        "months": len(rc),
        "max_abs_diff_weights": float(np.abs(wc - wq).max()),
        "max_abs_diff_monthly_return": float(np.abs(rc - rq).max()),
    }
    (RESULTS_DIR / "verification_backtest.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8")
    print(f"cumulative return  closed form {np.prod(1+rc)-1:+.8f}")
    print(f"cumulative return  circuit     {np.prod(1+rq)-1:+.8f}")
    print(f"Sharpe  closed form {summarise(closed,'c')['aggregate_sharpe']:.8f}"
          f"   circuit {summarise(circ,'q')['aggregate_sharpe']:.8f}")


if __name__ == "__main__":
    main()
