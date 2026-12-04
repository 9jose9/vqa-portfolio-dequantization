"""What effect could we have detected, on the real data.

It is run on the sector universe, which has the largest sample (252 months) and
is therefore the most favourable. If the minimum detectable effect is already
large there, it is larger still in the universes of the article.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years
from vqaudit.data import first_complete_year, load
from vqaudit.power import summarise
from vqaudit.strategies import baseline_strategy, vqa_strategy

warnings.filterwarnings("ignore")

BASELINES = ["max_sharpe", "min_variance", "risk_parity", "inverse_vol"]


def main():
    declaration = json.loads(Path("results/threshold_declaration.json").read_text())
    thresholds = {
        "nominal": float(declaration["umbral_sin_deflactar_z"]),
        "deflactado": float(declaration["umbral_deflactado_z"]),
    }
    print(f"thresholds: nominal {thresholds['nominal']:.4f}, "
          f"deflated {thresholds['deflactado']:.4f}")
    print()

    rows = []
    for universe in ("u15", "sectores"):
        prices = load(universe)
        years = list(range(first_complete_year(prices), 2025))
        reference = np.concatenate([
            r.monthly_returns for r in run_years(prices, years,
                                                 baseline_strategy("equal_weight"))])

        arms = {"vqa": vqa_strategy()}
        arms.update({name: baseline_strategy(name) for name in BASELINES})

        for name, fn in arms.items():
            values = np.concatenate([r.monthly_returns
                                     for r in run_years(prices, years, fn)])
            out = summarise(values, reference, thresholds)
            out.update({"universo": universe, "estrategia": name})
            rows.append(out)
            print(f"  {universe:9s} {name:12s} done")

    df = pd.DataFrame(rows)
    df.to_csv("results/power_analysis.csv", index=False)

    print()
    print(f"{'universe':10s} {'strategy':12s} {'months':>6s} {'obs diff':>9s} "
          f"{'MDE nom':>9s} {'MDE defl':>9s} {'power':>9s}")
    for _, r in df.iterrows():
        print(f"{r['universo']:10s} {r['estrategia']:12s} {r['meses']:6d} "
              f"{r['diferencia_observada']:+9.4f} {r['mde_nominal']:9.4f} "
              f"{r['mde_deflactado']:9.4f} {r['potencia_deflactado']:9.4f}")

    print()
    print("Months needed to detect the OBSERVED effect, after deflation:")
    for _, r in df.iterrows():
        needed = r["meses_para_lo_observado_deflactado"]
        if np.isfinite(needed):
            print(f"  {r['universo']:9s} {r['estrategia']:12s} "
                  f"{needed:10.0f} months = {needed/12:7.0f} years")


if __name__ == "__main__":
    main()
