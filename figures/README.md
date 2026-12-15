# Figures

Written by `scripts/make_figures.py`, each as PDF and PNG. The article prints
seven of them (its six figures, one of which has two panels stored as two
files); the others are the same figure for another universe and are kept
so that the choice of universe shown can be checked.

| File | In the article | Read from |
|---|---|---|
| `weight_blocks_sector` | yes | `results/weights_sector_budget400.csv` |
| `permutation_u15` | yes | `results/permtest_u15.csv`, `results/backtest_u15_0bps_2018_2024.csv` |
| `budget_sector` | yes | `results/budget_sweep_sector.csv` |
| `noise_collapse_sector`, `noise_collapse_broad` | yes | `results/noise_sweep_<universe>.csv` |
| `size_scaling` | yes | `results/size_sweep_broad.csv` |
| `effort_robustness` | yes | `results/effort_sweep_sector.csv` |
| `weight_blocks_broad`, `weight_blocks_u15` | no | `results/weights_<universe>_budget400.csv` |
| `permutation_sector`, `permutation_broad` | no | `results/permtest_<universe>.csv` and the backtest of the same years |
| `budget_broad`, `budget_u15` | no | `results/budget_sweep_<universe>.csv` |
| `noise_control_sector`, `noise_control_broad`, `noise_control_u15` | no | `results/random_tilt_<universe>.csv` |

`python scripts/make_figures.py --from-results` regenerates the seven figures of
the article from `results/` without recomputing anything. The others are drawn
only by `python scripts/make_figures.py` without `--from-results` (by default
for `sector`, `broad` and `u15`), which recomputes the weights of the block
figures, rewrites `results/weights_<universe>_budget400.csv` and therefore needs
the price data.
