"""La pista posicional de la seccion 14, contrastada con su propio barrido.

El contraste del mecanismo dejo esto: `alfabetico` y `agrupado` estan igual de
agrupados por clase --tres bloques contiguos cada uno-- y aun asi difieren en
0,088 de Sharpe. Lo unico que los separa es donde cae el bloque IWM/QQQ/SPY: en
las posiciones 20-22 o en las 0-2. Retirados esos tres tickers, las dos
secuencias son identicas.

Eso es una observacion sacada de dos puntos, y en `findings.md` esta escrita como
tal. Para que sea un mecanismo hace falta el barrido: recorrer la posicion del
bloque a lo largo de la cadena y ver si el Sharpe la sigue.

Hay dos resultados posibles y los dos dicen algo:

  - Si el Sharpe varia de forma sistematica con la posicion, el mecanismo es
    posicional y queda identificado: lo que decide el resultado es donde el mapa
    de lectura coloca a los activos que importan, no que agrupe por clase.
  - Si varia de forma erratica, entonces ni siquiera hay mecanismo: la diferencia
    de 0,088 entre alfabetico y agrupado es una realizacion mas de la misma
    arbitrariedad que ya mide la distribucion por permutacion, y la seccion 14 se
    cierra diciendo eso.

Ninguno de los dos rescata a la hipotesis del agrupamiento por clase, que ya esta
falsada.
"""
from __future__ import annotations

import argparse
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from vqaudit.backtest import run_years, summarise
from vqaudit.data import load
from vqaudit.strategies import baseline_strategy, vqa_strategy

warnings.filterwarnings("ignore")

BLOCK = ["IWM", "QQQ", "SPY"]


def order_with_block_at(tickers: list[str], position: int) -> list[str]:
    """El orden alfabetico con el bloque movido a `position`.

    El resto conserva su orden alfabetico relativo, de modo que la posicion del
    bloque es lo UNICO que cambia entre configuraciones. Es la misma condicion
    que hacia limpio el contraste alfabetico/agrupado, aplicada a toda la cadena.
    """
    rest = [t for t in tickers if t not in BLOCK]
    return rest[:position] + BLOCK + rest[position:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="amplio")
    ap.add_argument("--first-year", type=int, default=2006)
    ap.add_argument("--step", type=int, default=3)
    args = ap.parse_args()

    prices = load(args.universe)
    tickers = list(prices.columns)
    years = list(range(args.first_year, 2025))
    n_rest = len(tickers) - len(BLOCK)

    positions = list(range(0, n_rest + 1, args.step))
    if n_rest not in positions:
        positions.append(n_rest)

    alphabetical_position = [t for t in tickers if t not in BLOCK].index("EZU") + 1
    print(f"universo {args.universe}: {len(tickers)} activos, "
          f"{years[0]}-{years[-1]}")
    print(f"bloque {BLOCK} recorriendo {len(positions)} posiciones de 0 a {n_rest}")
    print(f"el orden alfabetico lo coloca en la posicion {alphabetical_position}")
    print()

    path = Path(f"results/position_sweep_{args.universe}.csv")
    rows, done = [], set()
    if path.exists():
        previous = pd.read_csv(path)
        rows = previous.to_dict("records")
        done = set(previous["estrategia"])
        print(f"reanudando: {len(done)} posiciones ya evaluadas")

    for position in positions:
        label = f"pos{position:02d}"
        if label in done:
            continue
        order = order_with_block_at(tickers, position)
        record = summarise(run_years(prices[order], years, vqa_strategy()), label)
        record["posicion"] = position
        record["orden"] = ",".join(order)
        rows.append(record)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"  posicion {position:2d}  Sharpe {record['sharpe_agregado']:.4f}  "
              f"retorno {record['retorno_medio_anual']*100:5.2f}%")

    if "equal_weight" not in done:
        record = summarise(run_years(prices, years,
                                     baseline_strategy("equal_weight")),
                           "equal_weight")
        record["posicion"] = np.nan
        record["orden"] = ""
        rows.append(record)
        pd.DataFrame(rows).to_csv(path, index=False)

    df = pd.DataFrame(rows)
    sweep = df[df["posicion"].notna()].sort_values("posicion")
    sharpe = sweep["sharpe_agregado"].to_numpy()
    pos = sweep["posicion"].to_numpy()

    print()
    print(sweep[["posicion", "retorno_medio_anual", "sharpe_agregado",
                 "turnover_medio"]].to_string(
        index=False, float_format=lambda v: f"{v:9.4f}"))

    # Correlacion de rango: mide tendencia sistematica sin suponer que sea lineal.
    from scipy import stats
    rho, p_rho = stats.spearmanr(pos, sharpe)

    print()
    print("HAY TENDENCIA CON LA POSICION?")
    print(f"  rango del Sharpe sobre las posiciones : {sharpe.max() - sharpe.min():.4f}")
    print(f"  desviacion tipica entre posiciones    : {sharpe.std(ddof=1):.4f}")
    print(f"  correlacion de Spearman posicion-Sharpe: {rho:+.4f} (p = {p_rho:.4f})")
    print(f"  mejor posicion : {int(pos[sharpe.argmax()]):2d} "
          f"con {sharpe.max():.4f}")
    print(f"  peor posicion  : {int(pos[sharpe.argmin()]):2d} "
          f"con {sharpe.min():.4f}")
    print(f"  el alfabetico  : posicion {alphabetical_position}")
    print()
    if p_rho < 0.05:
        print("  Tendencia sistematica: el mecanismo ES posicional.")
    else:
        print("  Sin tendencia sistematica: la diferencia entre alfabetico y")
        print("  agrupado es una realizacion mas de la arbitrariedad del orden,")
        print("  no un mecanismo posicional identificable.")


if __name__ == "__main__":
    main()
