"""Etapa 2: al backtest, con la mejor configuracion de cada brazo.

Declarada en `ANALYSIS_PLAN.md` antes de correr la etapa 1, para que no fuera un
anadido posterior. Contrasta P2 y P3.

La configuracion de cada brazo se **lee del CSV de la etapa 1** y se elige por
**coste de entrenamiento medio**, nunca por resultado fuera de muestra. Se lee en
lugar de escribirse a mano para que no haya forma de transcribir la que
convenga.

Por que sigue mereciendo la pena aunque P1 ya este resuelto: el circuito ajusta
PEOR el objetivo de entrenamiento que sus controles. Eso no cierra la cuestion,
la desplaza. Ajustar peor dentro de muestra es exactamente lo que H2 proponia
como mecanismo de regularizacion, de modo que un brazo que entrena peor todavia
podria rendir mejor fuera. Es la ultima via que le queda a la ventaja y hay que
medirla.
"""
from __future__ import annotations

import argparse
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.ansatz import classical_cosine, classical_tanh, paper_closed_form
from vqaudit.backtest import run_years, summarise
from vqaudit.baselines import annual_moments
from vqaudit.data import first_complete_year, load
from vqaudit.optimisers import optimise_with
from vqaudit.sharpe_test import sharpe_difference_test
from vqaudit.stats import holm_bonferroni
from vqaudit.strategies import baseline_strategy
from vqaudit.weights import equal_weight_fraction

warnings.filterwarnings("ignore")

READOUTS = {
    "vqc_L1_chain": paper_closed_form,
    "control_coseno": classical_cosine,
    "control_tanh": classical_tanh,
}


def tuned_strategy(readout, config: dict, seed: int = 42):
    """Brazo con la configuracion elegida en la etapa 1."""
    def strategy(window):
        n = window.shape[1]
        rets = window.pct_change().dropna()
        if len(rets) < 30:
            return np.ones(n) / n, True
        mu, cov = annual_moments(rets.to_numpy(), shrink=False)
        out = optimise_with(
            readout, n, mu, cov,
            optimiser=config["optimizador"],
            budget_evals=int(config["presupuesto"]),
            stepsize=0.01 if pd.isna(config["paso"]) else float(config["paso"]),
            init=config["inicializacion"],
            restarts=int(config["reinicios"]),
            seed=seed,
        )
        return out.weights, False
    return strategy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="sectores")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1])
    args = ap.parse_args()

    sweep = pd.read_csv(f"results/effort_sweep_{args.universe}.csv")
    prices = load(args.universe)
    years = list(range(first_complete_year(prices), 2025))

    chosen = {}
    print("CONFIGURACION ELEGIDA POR COSTE DE ENTRENAMIENTO (no por resultado)")
    for arm in READOUTS:
        block = sweep[sweep["brazo"] == arm]
        row = block.loc[block["coste_medio"].idxmin()].to_dict()
        chosen[arm] = row
        print(f"  {arm:16s} coste {row['coste_medio']:+.4f}  "
              f"{row['optimizador']}/{row['paso']}  "
              f"pres {int(row['presupuesto'])}  init {row['inicializacion']}  "
              f"reinicios {int(row['reinicios'])}")
    print()

    path = Path(f"results/effort_stage2_{args.universe}.csv")
    rows, series, done = [], {}, set()
    npz = Path(f"results/effort_stage2_series_{args.universe}.npz")
    if path.exists() and npz.exists():
        rows = pd.read_csv(path).to_dict("records")
        series = {k: v for k, v in np.load(npz).items()}
        done = set(series)
        print(f"reanudando: {len(done)} corridas hechas")

    plan = [(arm, s) for arm in READOUTS for s in args.seeds]
    plan.append(("equal_weight", -1))
    for arm, seed in plan:
        key = f"{arm}_s{seed}" if seed >= 0 else arm
        if key in done:
            continue
        fn = (baseline_strategy("equal_weight") if arm == "equal_weight"
              else tuned_strategy(READOUTS[arm], chosen[arm], seed))
        res = run_years(prices, years, fn)
        record = summarise(res, key)
        record["brazo"], record["semilla"] = arm, seed
        record["fraccion_equiponderada"] = float(np.mean(
            [equal_weight_fraction(w) for r in res for w in r.weights.values()]))
        rows.append(record)
        series[key] = np.concatenate([r.monthly_returns for r in res])
        pd.DataFrame(rows).to_csv(path, index=False)
        np.savez(npz, **series)
        print(f"  {key:24s} Sharpe {record['sharpe_agregado']:.4f}  "
              f"fraccion 1/N {record['fraccion_equiponderada']:.4f}")

    df = pd.DataFrame(rows)
    reference = series["equal_weight"]
    eq = float(df[df["brazo"] == "equal_weight"]["sharpe_agregado"].iloc[0])

    print()
    print(f"{'brazo':16s} {'Sharpe medio':>13s} {'sd':>8s} {'vs 1/N':>9s}")
    for arm in READOUTS:
        block = df[df["brazo"] == arm]["sharpe_agregado"]
        print(f"{arm:16s} {block.mean():13.4f} {block.std(ddof=1):8.4f} "
              f"{block.mean() - eq:+9.4f}")
    print(f"{'equal_weight':16s} {eq:13.4f}")

    print()
    print("CONTRASTE P2: el circuito afinado contra sus controles afinados")
    pvals, detail = {}, {}
    for control in ("control_coseno", "control_tanh"):
        for s in args.seeds:
            a, b = series[f"vqc_L1_chain_s{s}"], series[f"{control}_s{s}"]
            lw = sharpe_difference_test(a, b, n_boot=2000, block=6)
            pvals[f"{control}_s{s}"] = lw["p_bootstrap"]
            detail[f"{control}_s{s}"] = lw
    corrected = holm_bonferroni(pvals)
    wins = 0
    for name in sorted(corrected, key=lambda k: corrected[k]["p"]):
        lw, c = detail[name], corrected[name]
        ok = lw["diferencia"] > 0 and c["rechaza"]
        wins += int(ok)
        print(f"  {name:22s} dif {lw['diferencia']:+.4f}  z {lw['estadistico']:+6.3f}"
              f"  p {c['p']:.4f}  Holm {'SI' if c['rechaza'] else 'no'}")

    diffs = [detail[k]["diferencia"] for k in detail]
    print()
    print(f"  favorables al circuito y con Holm : {wins} de {len(pvals)}")
    print(f"  ventaja media                    : {np.mean(diffs):+.4f}")
    print(f"  suelo de ruido de la seccion 19  : 0.1200")
    print(f"  P2 se cumple (no supera el suelo): "
          f"{bool(abs(np.mean(diffs)) < 0.120)}")


if __name__ == "__main__":
    main()
