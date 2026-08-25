"""Que efecto habriamos podido detectar, sobre los datos reales.

Se corre sobre el universo sectorial, que es el de mayor muestra --252 meses-- y
por tanto el mas favorable. Si alli el efecto minimo detectable ya es grande, en
los universos del articulo lo es mas.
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
    print(f"umbrales: nominal {thresholds['nominal']:.4f}, "
          f"deflactado {thresholds['deflactado']:.4f}")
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
            print(f"  {universe:9s} {name:12s} listo")

    df = pd.DataFrame(rows)
    df.to_csv("results/power_analysis.csv", index=False)

    print()
    print(f"{'universo':10s} {'estrategia':12s} {'meses':>6s} {'dif obs':>9s} "
          f"{'MDE nom':>9s} {'MDE defl':>9s} {'potencia':>9s}")
    for _, r in df.iterrows():
        print(f"{r['universo']:10s} {r['estrategia']:12s} {r['meses']:6d} "
              f"{r['diferencia_observada']:+9.4f} {r['mde_nominal']:9.4f} "
              f"{r['mde_deflactado']:9.4f} {r['potencia_deflactado']:9.4f}")

    print()
    print("Meses necesarios para detectar el efecto OBSERVADO, tras deflactar:")
    for _, r in df.iterrows():
        needed = r["meses_para_lo_observado_deflactado"]
        if np.isfinite(needed):
            print(f"  {r['universo']:9s} {r['estrategia']:12s} "
                  f"{needed:10.0f} meses = {needed/12:7.0f} anos")


if __name__ == "__main__":
    main()
