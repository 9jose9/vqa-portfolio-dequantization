"""Universos del articulo auditado, y auditoria de disponibilidad.

El articulo declara un backtest 2000-2024, pero varios de sus activos son ETF
que no existian en 2000. `availability` lo hace explicito, y `first_complete_year`
calcula el primer ano cuya ventana de entrenamiento de cinco anos esta
completa. Todo resultado anterior a esa fecha se apoya en una ventana que
`pct_change().dropna()` ha encogido en silencio, porque `dropna` elimina la fila
entera en cuanto un activo falta.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

UNIVERSES: dict[str, list[str]] = {
    "u5": ["VOO", "VXUS", "BND", "BNDX", "GLD"],
    "u10": ["VOO", "VXUS", "BND", "BNDX", "VNQ", "GLD", "AAPL", "MSFT", "NVDA", "JNJ"],
    "u15": ["VOO", "VXUS", "BND", "BNDX", "VNQ", "GLD", "AAPL", "MSFT", "NVDA",
            "JNJ", "MRK", "XOM", "WMT", "PG", "JPM"],
    # Los nueve SPDR sectoriales originales. No es un universo del articulo
    # auditado, y por eso mismo importa: sirve para comprobar si el mecanismo
    # depende de aquel universo o es del metodo.
    #
    # Tiene dos propiedades que los otros tres no tienen. Primero, **no hay
    # sesgo de supervivencia**: los sectores no desaparecen ni se eligen por
    # haber rendido bien, mientras que u5, u10 y u15 se escribieron en 2025 y
    # contienen a NVDA. Segundo, cotizan sin interrupcion desde 1999, de modo
    # que la muestra pasa de nueve anos utiles a veinticinco.
    "sectores": ["XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB"],
    # Universo grande y limpio: ETF de pais de iShares (1996) mas sectoriales
    # SPDR (1998) mas tres indices amplios. Treinta y dos activos, todos vivos
    # desde julio de 2000, primer ano con ventana completa 2006.
    #
    # No hay sesgo de supervivencia: son indices de pais y de sector, no
    # empresas elegidas por haber rendido bien. Y el tamano importa por si
    # mismo, porque la ley de escala predice que el sesgo hacia 1/N CRECE con
    # el numero de activos: a n = 32 el producto acumulado de cosenos vale
    # e^-16 en la cola, de modo que casi todos los pesos deberian ser
    # indistinguibles entre si.
    "amplio": ["EWA", "EWC", "EWD", "EWG", "EWH", "EWI", "EWJ", "EWK", "EWL",
               "EWM", "EWN", "EWO", "EWP", "EWQ", "EWS", "EWU", "EWW", "EWY",
               "EWZ", "EZU", "IWM", "QQQ", "SPY", "XLB", "XLE", "XLF", "XLI",
               "XLK", "XLP", "XLU", "XLV", "XLY"],
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download(name: str, start="1999-01-01", end="2024-12-31") -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(UNIVERSES[name], start=start, end=end,
                     auto_adjust=True, progress=False)["Close"]
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(DATA_DIR / f"prices_{name}.csv")
    return df


def load(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"prices_{name}.csv"
    if not path.exists():
        return download(name)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def availability(prices: pd.DataFrame) -> pd.DataFrame:
    """Primera cotizacion de cada activo, en el orden en que llegan las columnas.

    El orden importa y por eso se reporta: `yfinance` devuelve las columnas
    ordenadas alfabeticamente, y ese es el orden en que los activos se asignan a
    los cables del circuito.
    """
    rows = []
    for position, col in enumerate(prices.columns):
        first = prices[col].first_valid_index()
        rows.append({"posicion_cable": position, "activo": col,
                     "primera_cotizacion": None if first is None else first.date()})
    return pd.DataFrame(rows)


def first_complete_year(prices: pd.DataFrame, window_years: int = 5) -> int:
    complete = prices.dropna()
    if complete.empty:
        raise ValueError("no hay ninguna fecha con todos los activos disponibles")
    return int(complete.index[0].year) + window_years


def window_shrinkage(prices: pd.DataFrame, year: int, window_years: int = 5) -> dict:
    """Cuanta muestra pierde la ventana de un ano por culpa de los NaN."""
    end = pd.Timestamp(f"{year}-01-01") - pd.DateOffset(days=1)
    win = prices.loc[end - pd.DateOffset(years=window_years): end]
    surviving = len(win.pct_change().dropna())
    return {
        "year": year,
        "filas_nominales": int(len(win)),
        "filas_efectivas": int(surviving),
        "fraccion_conservada": float(surviving / max(len(win), 1)),
        "activos_incompletos": [c for c in win.columns if win[c].isna().any()],
    }
