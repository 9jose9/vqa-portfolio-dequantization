"""El VQA bate a 1/N. Lo bate tambien el ruido calibrado a su misma desviacion?

La ventaja del VQA sobre la equiponderada sobrevive a Holm en el universo de
quince activos. Antes de atribuirla al algoritmo hay que descartar la
explicacion mas simple: el universo se eligio en 2025 y contiene supervivientes,
de modo que cualquier desviacion respecto de 1/N tiene esperanza positiva frente
a 1/N.

Se calibra un ruido cuya distancia L1 media a la equiponderada iguala la del
VQA, y se corre el mismo backtest. Si el ruido rinde igual, la ventaja no es del
algoritmo.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import load
from vqaudit.random_tilt import (calibrate_strength, frozen_tilt_strategy,
                                 random_tilt_strategy)
from vqaudit.stats import holm_bonferroni, paired_test
from vqaudit.strategies import baseline_strategy, vqa_strategy
from vqaudit.weights import equal_weight_fraction

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="u15")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--first-year", type=int, default=2016)
    ap.add_argument("--last-year", type=int, default=2024)
    args = ap.parse_args()

    prices = load(args.universe)
    n = prices.shape[1]
    years = list(range(args.first_year, args.last_year + 1))

    # 1. Cuanto se desvia el VQA de 1/N, de media, a lo largo del backtest.
    vqa_res = run_years(prices, years, vqa_strategy())
    target = float(np.mean([
        np.abs(w - 1.0 / n).sum() for r in vqa_res for w in r.weights.values()
    ]))
    strength = calibrate_strength(n, target)
    print(f"universo {args.universe}: {n} activos, anos {years[0]}-{years[-1]}")
    print(f"distancia L1 media del VQA a 1/N : {target:.4f}")
    print(f"intensidad de ruido equivalente  : {strength:.4f}")
    print()

    arms = {"vqa_seed42": vqa_strategy(), "equal_weight": baseline_strategy("equal_weight")}
    for s in args.seeds:
        arms[f"ruido_rotando_s{s}"] = random_tilt_strategy(strength, seed=s)
        arms[f"ruido_fijo_s{s}"] = frozen_tilt_strategy(strength, seed=s)

    rows, monthly = [], {}
    for name, fn in arms.items():
        res = run_years(prices, years, fn)
        record = summarise(res, name)
        record["fraccion_equiponderada"] = float(np.mean(
            [equal_weight_fraction(w) for r in res for w in r.weights.values()]))
        rows.append(record)
        monthly[name] = np.concatenate([r.monthly_returns for r in res])

    df = pd.DataFrame(rows)
    df.to_csv(f"results/random_tilt_{args.universe}.csv", index=False)

    def block(prefix):
        sub = df[df["estrategia"].str.startswith(prefix)]
        return sub["retorno_medio_anual"], sub["sharpe_agregado"]

    print(df[["estrategia", "retorno_medio_anual", "sharpe_agregado",
              "turnover_medio", "fraccion_equiponderada"]].to_string(
        index=False, float_format=lambda v: f"{v:9.4f}"))

    vqa_ret = float(df.loc[df["estrategia"] == "vqa_seed42", "retorno_medio_anual"].iloc[0])
    vqa_sh = float(df.loc[df["estrategia"] == "vqa_seed42", "sharpe_agregado"].iloc[0])
    eq_ret = float(df.loc[df["estrategia"] == "equal_weight", "retorno_medio_anual"].iloc[0])
    eq_sh = float(df.loc[df["estrategia"] == "equal_weight", "sharpe_agregado"].iloc[0])

    print()
    for label, prefix in [("ruido que rota", "ruido_rotando"), ("ruido fijo", "ruido_fijo")]:
        ret, sh = block(prefix)
        print(f"{label}: retorno {ret.mean()*100:6.2f}% (sd {ret.std(ddof=1)*100:5.2f})   "
              f"Sharpe {sh.mean():.3f} (sd {sh.std(ddof=1):.3f})")
        print(f"  el VQA queda en el percentil {100*(ret < vqa_ret).mean():5.1f}% de retorno "
              f"y {100*(sh < vqa_sh).mean():5.1f}% de Sharpe frente a este ruido")
        print(f"  fraccion del ruido que bate a 1/N: retorno "
              f"{100*(ret > eq_ret).mean():5.1f}%, Sharpe {100*(sh > eq_sh).mean():5.1f}%")

    pvals = {name: paired_test(series, monthly["equal_weight"])["p"]
             for name, series in monthly.items() if name != "equal_weight"}
    corrected = holm_bonferroni(pvals)
    rejecting = [k for k, v in corrected.items() if v["rechaza"]]
    print()
    print(f"Brazos que baten a 1/N con Holm: {len(rejecting)} de {len(pvals)}")
    for name in rejecting:
        print(f"  {name}")


if __name__ == "__main__":
    main()
