# Price data

The price files are **not distributed** with this repository. They are daily
closing prices from Yahoo Finance, and the vendor's terms do not clearly allow
redistribution. This directory holds what is needed to obtain them and to check
whether a copy matches the one behind the published results.

## The snapshot used in the article

| File | Universe | Assets | First date | Last date |
|---|---|--:|---|---|
| `prices_u5.csv` | five-asset | 5 | 2004-11-18 | 2024-12-30 |
| `prices_u10.csv` | ten-asset | 10 | 2000-01-03 | 2024-12-30 |
| `prices_u15.csv` | fifteen-asset | 15 | 2000-01-03 | 2024-12-30 |
| `prices_sector.csv` | sector | 9 | 1999-01-04 | 2024-12-30 |
| `prices_broad.csv` | 32-asset | 32 | 1995-01-03 | 2024-12-30 |

All five were retrieved through the `yfinance` library on 24 and 25 August 2026,
with `auto_adjust=True` (prices adjusted for splits and dividends). The ticker
lists are in `vqaudit/data.py` (`UNIVERSES`) and in the supplementary file of the article.
Each file has a `Date` column followed by one column per ticker, in the
alphabetical order in which the vendor returns them. That order matters: it is
the order in which assets are assigned to qubits.

`SHA256SUMS` contains the SHA-256 digest of each file of that snapshot.

## Obtaining the data

`vqaudit.data.load(name)` reads `data/prices_<name>.csv` and, if the file is
missing, downloads it:

```bash
python -c "from vqaudit.data import UNIVERSES, download; [download(u) for u in UNIVERSES]"
(cd data && sha256sum -c SHA256SUMS)
```

When the file exists, `load` compares it with its digest and says on standard
error if it is not the snapshot of the article.

A fresh download will usually **not** match the digests. Adjusted prices are
recomputed by the vendor whenever a dividend is paid, so the whole history of a
series shifts slightly over time, and the vendor also revises data. Results
obtained from a fresh download should agree with the published ones closely but
not to the last digit.

For an exact reproduction, the snapshot is available from the corresponding
author on request. The derived datasets in `results/` were all computed from it
and can be inspected and re-analysed without the prices. Regenerating them, and
the two checks that store nothing (`scripts/verify_backtest_equivalence.py` and
`scripts/check_order_convergence.py`), does require the prices.

## Known properties of the universes

The three universes `u5`, `u10` and `u15` are inherited from the configuration
the article audits and carry survivorship and selection bias. `sector` and
`broad` contain only index funds; they exclude selection on individual
companies, but they were not built by a point-in-time rule and do not exclude
the survival of the funds themselves. The article discusses this in its data
and limitations sections.
