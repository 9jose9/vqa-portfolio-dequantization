"""Sensibilidad a las dos elecciones libres del analisis.

Ninguna de las dos esta determinada por los datos, y las dos las elegi yo. Si
las conclusiones dependieran de ellas, serian conclusiones sobre mis elecciones.

**Longitud de bloque del bootstrap.** Se fijo en 6 meses. Demasiado corta
destruye la dependencia serial que se quiere conservar; demasiado larga reduce
el numero efectivo de bloques y ensancha el intervalo sin motivo.

**Ancho de banda del estimador HAC** del contraste de Sharpe. Por defecto sigue
la regla `T^(1/3)`, que es una convencion, no un resultado.

Se reportan las conclusiones --si el intervalo incluye el cero, si el
estadistico supera el umbral-- y no solo los numeros, porque lo que importa es
si cambia la decision.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years
from vqaudit.data import load
from vqaudit.sharpe_test import sharpe_difference_se, sharpe_difference_test
from vqaudit.stats import stationary_bootstrap_ci
from vqaudit.strategies import baseline_strategy, vqa_strategy

warnings.filterwarnings("ignore")

BLOCKS = [1, 3, 6, 12, 24]
BANDWIDTHS = [1, 3, 6, 12, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="amplio")
    ap.add_argument("--first-year", type=int, default=2006)
    args = ap.parse_args()

    threshold = float(json.loads(
        Path(f"results/threshold_{args.universe}.json").read_text())["umbral_deflactado_z"])

    prices = load(args.universe)
    years = list(range(args.first_year, 2025))
    reference = np.concatenate([r.monthly_returns for r in run_years(
        prices, years, baseline_strategy("equal_weight"))])
    values = np.concatenate([r.monthly_returns for r in run_years(
        prices, years, vqa_strategy())])
    diff = values - reference

    print(f"universo {args.universe}, {len(diff)} meses, umbral z = {threshold:.4f}")
    print()

    print("SENSIBILIDAD A LA LONGITUD DE BLOQUE DEL BOOTSTRAP")
    print(f"{'bloque':>7s} {'IC95 inferior':>14s} {'IC95 superior':>14s} {'incluye 0':>10s}")
    rows = []
    for block in BLOCKS:
        lo, hi = stationary_bootstrap_ci(diff, n_boot=4000, block=float(block), seed=0)
        rows.append({"parametro": "bloque", "valor": block, "lo": lo, "hi": hi,
                     "incluye_cero": bool(lo <= 0 <= hi)})
        print(f"{block:7d} {lo*100:14.4f} {hi*100:14.4f} {str(lo <= 0 <= hi):>10s}")

    print()
    print("SENSIBILIDAD AL ANCHO DE BANDA HAC DEL CONTRASTE DE SHARPE")
    print(f"{'banda':>7s} {'error tipico':>13s} {'z':>8s} {'supera umbral':>14s}")
    for bandwidth in BANDWIDTHS:
        se = sharpe_difference_se(values, reference, bandwidth=bandwidth)
        out = sharpe_difference_test(values, reference, n_boot=1500,
                                     bandwidth=bandwidth)
        label = "T^(1/3)" if bandwidth is None else str(bandwidth)
        rows.append({"parametro": "banda_hac", "valor": label,
                     "error_tipico": se, "z": out["estadistico"],
                     "supera": bool(out["estadistico"] > threshold)})
        print(f"{label:>7s} {se:13.5f} {out['estadistico']:8.3f} "
              f"{str(out['estadistico'] > threshold):>14s}")

    pd.DataFrame(rows).to_csv(f"results/sensitivity_{args.universe}.csv", index=False)

    blocks = [r for r in rows if r["parametro"] == "bloque"]
    bands = [r for r in rows if r["parametro"] == "banda_hac"]
    print()
    print(f"la conclusion del intervalo cambia con el bloque: "
          f"{len({r['incluye_cero'] for r in blocks}) > 1}")
    print(f"la conclusion del contraste cambia con la banda : "
          f"{len({r['supera'] for r in bands}) > 1}")


if __name__ == "__main__":
    main()
