# Results

Every experimental number in the article comes from a file in this directory,
except the rows of Table 1 that are assertions of the test suite. The files are
written by the scripts listed below. The only values not computed by them are
two reference figures taken from the log of an earlier run, which
`block_deflation_*.json` stores under keys ending in `_from_log`. The only
changes made outside the scripts are the renaming described below. Running a
script again overwrites its own files, so regenerate in a copy of the
repository if you want to compare with the stored ones.

Universe names used in file names: `u5`, `u10`, `u15` (the three inherited
universes), `sector` (nine sector funds) and `broad` (thirty-two country,
sector and broad-index funds). File names, column
names, keys and labels were in Spanish when the experiments were run and were
renamed to English on 14 December 2026, together with the code that reads and
writes them. No number was changed: every file was compared with its earlier
version, which remains in the history of the repository. The most frequent
columns are described at the end of this page.

## Periods

Each backtest ends in 2024 and starts in the year of the first date on which
every asset of the universe has a price, plus five: 2018 for `u5`, `u10` and
`u15` (84 months) and 2004 for `sector` (252 months).
In the first months of that year the window still reaches back before the
youngest fund was listed; the rows with a missing price are dropped, so those
windows are shorter than five years: at worst, in January, 106 of 1,260 daily
rows are lost in the inherited universes (2018) and 146 of 1,257 in `broad`
(2005). From July 2018 and from August 2005 every window is complete, as is
every window of `sector`, and every window of `broad` from 2006.
For `broad` the year given by the data is
2005 (240 months), and it is the one used by the final analysis and the files
derived from it (`final_analysis_*`, `drift_robustness_10bps.csv`,
`buy_and_hold_robustness.csv`, `block_deflation_*`). The backtests, sweeps,
permutation tests and declared threshold of `broad` start in 2006 (228 months),
as the article states, and so does `secondary_mean_return_realised.csv`, which
covers `broad` over 2006-2024 and `u15` over 2016-2024. `ansatz_sweep_u10.csv`
covers 2019-2024. Files
whose name carries a year range cover exactly that range. The inherited
universes were also run from 2016, the start used by the configuration the
article audits: `permutation_u*.csv`, `budget_sweep_u*.csv` and
`random_tilt_u*.csv` cover 2016-2024 (108 months), whereas `permtest_u15.csv`
covers 2018-2024.

## Files and the scripts that write them

| File | Written by | Content |
|---|---|---|
| `backtest_<universe>_<cost>bps_<first>_<last>.csv` | `run_backtest.py` | Rolling backtest of five classical methods and five seeds of the circuit, at 0 and 10 bp, over the years in the file name |
| `final_analysis_<cost>bps.csv` | `run_final_analysis.py` | Sharpe-difference tests against `1/N` on the declared metric, with Holm correction per universe |
| `configuration_ledger.json` | `build_ledger.py` | Count of the configurations evaluated in the project, from grids transcribed in the script. It is not an exact inventory of the files in this directory; `REPRODUCE.md` lists the differences |
| `block_deflation_<count>.json` | `run_block_deflation_and_drift.py` | Deflated threshold at the ledger count in the file name, equicorrelated and block-structured; the article quotes the largest count |
| `drift_robustness_10bps.csv` | `run_block_deflation_and_drift.py` | The 45 series of the final analysis and the 1/N reference of each universe, with turnover measured against target and against drifted weights |
| `final_analysis_10bps_realised.csv` | `run_realised_turnover.py` | The final analysis at 10 bp with costs charged on realised turnover; these are the 10 bp figures of the article |
| `secondary_mean_return_realised.csv` | `run_realised_turnover.py` | Paired test on the mean monthly return, with Holm, at 0 bp and at 10 bp under both turnover measures |
| `noise_sweep_<universe>_realised.csv` | `run_realised_turnover.py` | The noise sweep with mean turnover under both measures |
| `buy_and_hold_robustness.csv` | `run_buy_and_hold_robustness.py` | The final analysis with the return within the month computed for a portfolio held without daily rebalancing, next to the inherited computation |
| `execution_delay.csv` | `run_execution_delay.py` | The analysis specified in `PRESPECIFICATION_EXECUTION_DELAY.md`: the final analysis with the portfolio bought one trading day later, next to the stored one |
| `finite_shots_<universe>.csv` | `run_finite_shots.py` | The analysis specified in `PRESPECIFICATION_FINITE_SHOTS.md`: backtests with the readout estimated from a finite number of shots, at three depolarising levels |
| `sampled_training_<universe>.csv` | `run_sampled_training.py` | The analysis specified in `PRESPECIFICATION_SAMPLED_TRAINING.md`: backtests with the angles trained on sampled values by the parameter-shift rule and read from fresh shots, at two depolarising levels and two shot counts |
| `threshold_<universe>.json` | `declare_threshold.py` | Deflated threshold that the strengthened contrast has to exceed. The history shows it declared before the contrast for `sector` only, under the name `threshold_declaration.json`; for `broad` threshold and contrast were committed together (see `REPRODUCE.md`) |
| `threshold_declaration.json` | `declare_threshold.py`, as first committed | The declaration named in `PRESPECIFICATION_STRONG_VQA.md`. The script wrote it under this name before it took a `--universe` argument; it is identical to `threshold_sector.json` and is kept because the pre-specification cites it. Its keys, the text of its `metric` field and the name of the universe were translated to English on 14 December 2026 with the numbers untouched; the dated record is the file as first committed on 25 August 2026, which remains in the history |
| `strong_vqa_<universe>.csv` | `run_strong_vqa.py` | The contrast specified in `PRESPECIFICATION_STRONG_VQA.md` |
| `power_analysis.csv` | `run_power_analysis.py` | Minimum detectable effect on the sector universe and, for comparison, on the 15-asset universe |
| `sensitivity_<universe>.csv` | `run_sensitivity.py` | Sensitivity to the bootstrap block length and the HAC bandwidth |
| `permutation_<universe>.csv` | `run_permutation.py` | Dispersion of the result under the original order and 29 relabellings of the assets |
| `permtest_<universe>.csv` | `run_permutation_test.py` | Permutation test of the asset order, 200 relabellings |
| `ordering_mechanism_broad.csv`, `position_sweep_broad.csv` | `run_ordering_mechanism.py`, `run_position_sweep.py` | Two attempts to explain the dependence on asset order |
| `budget_sweep_<universe>.csv` | `run_budget_sweep.py` | Result as a function of the optimiser budget |
| `weights_<universe>_budget400.csv` | `make_figures.py` | Month-by-month weights of the circuit at a budget of 400, the configuration the budget sweep evaluates at that budget; drawn in the weight figures |
| `random_tilt_<universe>.csv` | `run_random_tilt.py` | Control: random tilts of `1/N` calibrated to the circuit's deviation |
| `ansatz_sweep_<universe>.csv` | `run_ansatz_sweep.py` | Depth and entangling topology, with classical controls |
| `h1_runs_sector.csv`, `h1_series_sector.npz` | `run_h1_contrast.py` | Circuit against control across seeds, with the monthly series |
| `noise_sweep_<universe>.csv` | `run_noise_sweep.py` | Backtests under depolarising noise, angles retrained at each level |
| `size_sweep_broad.csv` | `run_size_sweep.py` | Sweep over eight universe sizes, specified in `ANALYSIS_PLAN.md` |
| `effort_sweep_sector.csv` | `run_effort_sweep.py` | Stage 1 of the effort sweep: training cost reached by each configuration |
| `effort_stage2_sector.csv`, `effort_stage2_series_sector.npz` | `run_effort_stage2.py` | Stage 2: backtest of the best configuration of each arm |
| `reachability_fraction.csv` | `run_reachability.py` | Fraction of the simplex the readout attains, by two independent routes |
| `reachability_windows_<universe>.csv` | `run_reachability.py` | Window by window: whether the classical optimum is reachable, and the training gap |
| `reachable_optimum_sector.csv` | `run_reachable_optimum.py` | Optimum over the reachable set, specified in `PRESPECIFICATION_REACHABLE_OPTIMUM.md` |
| `verification_backtest.json` | `verify_backtest_equivalence.py` | Largest discrepancy in weights and in monthly returns between the simulated circuit and the closed form, along two years of backtest of the 15-asset universe |
| `order_invariance_sector.csv` | `check_order_convergence.py` | Order-invariance error of the audited circuit and of the strengthened arm, by number of orders averaged |
| `benchmark_robustness.csv` | `run_benchmark_robustness.py` | Dependence of the classical benchmark on the solver and on the return and covariance estimators |

`scripts/report_tables.py` only reads these files and prints the thirteen tables
of the article. `scripts/report_from_results.py` does the same with the figures
added in the first revision of the article. `scripts/make_figures.py` reads
them and writes `figures/`.

## Glossary of column names

| Column | Meaning |
|---|---|
| `universe`, `strategy`, `arm` | universe; method or variant evaluated; arm of a comparison |
| `seed`, `window`, `draw` | seed of the initialisation; training window; nested draw of the size sweep |
| `years`, `months` | years of the backtest, as a count in most files and as a range (`2006-2024`) in some; number of months |
| `fallbacks` | number of rebalancing dates on which the strategy did not return a solution of its own (the optimiser failed, or the training window was too short) and a fallback portfolio was used |
| `generated` | date and time at which the file was written; it is the only column that differs when a file is regenerated |
| `aggregate_sharpe` | aggregate Sharpe ratio, the declared primary metric |
| `mean_annual_return` | mean annual return |
| `mean_turnover` | mean monthly turnover |
| `equal_weight_share` | closeness-to-equal-weight statistic |
| `sharpe_diff`, `z_sharpe`, `p_ledoit_wolf` | Sharpe difference against `1/N`, its test statistic and p-value |
| `holm_threshold`, `holm_rejects` | Holm threshold at that rank; whether the null is rejected |
| `ci95_lo`, `ci95_hi` | bounds of the 95% interval |
| `deflated_threshold_z` | deflated threshold for the test statistic |
| `configurations` | number of configurations in the ledger |
| `budget`, `restarts` | optimiser budget; number of restarts |
| `reachable`, `gap`, `margin` | whether the optimum of the control is reachable; training-cost gap; feasibility margin |
| `control_cost`, `circuit_cost` | training cost of the classical control and of the circuit |
| `representation_gap`, `search_gap_nm`, `audited_optimisation_gap` | representation gap, search gap (best of 25 restarts), optimisation gap of the audited configuration |
