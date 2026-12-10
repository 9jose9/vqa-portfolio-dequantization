# Results

Every number in the article comes from a file in this directory. The files are
written by the scripts listed below and are never edited by hand. A new analysis
writes a new file; it does not overwrite an existing one.

Universe names used in file names: `u5`, `u10`, `u15` (the three inherited
universes), `sectores` (nine sector funds) and `amplio` (thirty-two country,
sector and broad-index funds). Column names are in Spanish, as produced by the
code at the time each experiment was run; they are left unchanged so that the
files remain byte-identical to the ones the article was written from. The most
frequent ones are translated at the end of this page.

## Files and the scripts that write them

| File | Written by | Content |
|---|---|---|
| `backtest_<universe>_<cost>bps[_<years>].csv` | `run_backtest.py` | Rolling backtest of five classical methods and five seeds of the circuit, at 0 and 10 bp |
| `final_analysis_<cost>bps.csv` | `run_final_analysis.py` | Sharpe-difference tests against `1/N` on the declared metric, with Holm correction per universe |
| `configuration_ledger.json` | `build_ledger.py` | Count of every configuration evaluated in the project, from the declared grids |
| `block_deflation_<count>.json` | `run_revision_checks.py` | Deflated threshold at the ledger count in the file name, equicorrelated and block-structured; the article quotes the largest count |
| `drift_robustness_10bps.csv` | `run_revision_checks.py` | The 45 series of the final analysis with turnover measured against target and against drifted weights |
| `final_analysis_10bps_realised.csv` | `run_realised_turnover.py` | The final analysis at 10 bp with costs charged on realised turnover; these are the 10 bp figures of the article |
| `secondary_mean_return_realised.csv` | `run_realised_turnover.py` | Paired test on the mean monthly return, with Holm, at 0 bp and at 10 bp under both turnover measures |
| `noise_sweep_<universe>_realised.csv` | `run_realised_turnover.py` | The noise sweep with mean turnover under both measures |
| `buy_and_hold_robustness.csv` | `run_buy_and_hold_robustness.py` | The final analysis with the return within the month computed for a portfolio held without daily rebalancing, next to the inherited computation |
| `finite_shots_<universe>.csv` | `run_finite_shots.py` | The analysis specified in `PRESPECIFICATION_FINITE_SHOTS.md`: backtests with the readout estimated from a finite number of shots, at three depolarising levels |
| `sampled_training_<universe>.csv` | `run_sampled_training.py` | The analysis specified in `PRESPECIFICATION_SAMPLED_TRAINING.md`: backtests with the angles trained on sampled values by the parameter-shift rule and read from fresh shots, at two depolarising levels and two shot counts |
| `threshold_<universe>.json`, `threshold_declaration.json` | `declare_threshold.py`, `run_power_analysis.py` | Thresholds declared before the contrasts they judge |
| `strong_vqa_<universe>.csv` | `run_strong_vqa.py` | The contrast specified in `PRESPECIFICATION_STRONG_VQA.md` |
| `power_analysis.csv` | `run_power_analysis.py` | Minimum detectable effect on the sector universe |
| `sensitivity_<universe>.csv` | `run_sensitivity.py` | Sensitivity to the bootstrap block length and the HAC bandwidth |
| `permutation_<universe>.csv` | `run_permutation.py` | Dispersion of the result under 30 relabellings of the assets |
| `permtest_<universe>.csv` | `run_permutation_test.py` | Permutation test of the asset order, 200 relabellings |
| `ordering_mechanism_amplio.csv`, `position_sweep_amplio.csv` | `run_ordering_mechanism.py`, `run_position_sweep.py` | Two attempts to explain the dependence on asset order |
| `budget_sweep_<universe>.csv` | `run_budget_sweep.py` | Result as a function of the optimiser budget |
| `random_tilt_<universe>.csv` | `run_random_tilt.py` | Control: random tilts of `1/N` calibrated to the circuit's deviation |
| `ansatz_sweep_<universe>.csv` | `run_ansatz_sweep.py` | Depth and entangling topology, with classical controls |
| `h1_runs_sectores.csv`, `h1_series_sectores.npz` | `run_h1_contrast.py` | Circuit against control across seeds, with the monthly series |
| `noise_sweep_<universe>.csv` | `run_noise_sweep.py` | Backtests under depolarising noise, angles retrained at each level |
| `size_sweep_amplio.csv` | `run_size_sweep.py` | Sweep over eight universe sizes, specified in `ANALYSIS_PLAN.md` |
| `effort_sweep_sectores.csv` | `run_effort_sweep.py` | Stage 1 of the effort sweep: training cost reached by each configuration |
| `effort_stage2_sectores.csv`, `effort_stage2_series_sectores.npz` | `run_effort_stage2.py` | Stage 2: backtest of the best configuration of each arm |
| `reachability_fraction.csv` | `run_reachability.py` | Fraction of the simplex the readout attains, by two independent routes |
| `reachability_windows_<universe>.csv` | `run_reachability.py` | Window by window: whether the classical optimum is reachable, and the training gap |
| `reachable_optimum_sectores.csv` | `run_reachable_optimum.py` | Optimum over the reachable set, specified in `PRESPECIFICATION_REACHABLE_OPTIMUM.md` |
| `benchmark_robustness.csv` | `run_benchmark_robustness.py` | Dependence of the classical benchmark on the solver and on the return and covariance estimators |

`scripts/report_revision_r1.py` only reads these files and prints the figures
added in the first revision of the article. `scripts/make_figures.py` reads
them and writes `figures/`.

## Glossary of column names

| Column | Meaning |
|---|---|
| `universo`, `estrategia`, `brazo` | universe, strategy, arm |
| `semilla`, `ventana`, `extraccion` | seed, training window, draw |
| `anos`, `meses` | years, months |
| `sharpe_agregado` | aggregate Sharpe ratio, the declared primary metric |
| `retorno_medio_anual` | mean annual return |
| `turnover_medio` | mean monthly turnover |
| `fraccion_equiponderada` | closeness-to-equal-weight statistic |
| `dif_sharpe`, `z_sharpe`, `p_ledoit_wolf` | Sharpe difference against `1/N`, its test statistic and p-value |
| `holm_umbral`, `holm_rechaza` | Holm threshold at that rank; whether the null is rejected |
| `ic95_lo`, `ic95_hi` | bounds of the 95% interval |
| `umbral_deflactado_z` | deflated threshold for the test statistic |
| `configuraciones` | number of configurations in the ledger |
| `presupuesto`, `reinicios` | optimiser budget, restarts |
| `alcanzable`, `brecha`, `margen` | reachable, gap, feasibility margin |
| `coste_control`, `coste_circuito` | training cost of the classical control and of the circuit |
| `brecha_representacion`, `brecha_busqueda_nm`, `brecha_optimizacion_auditada` | representation gap, search gap (best of 25 restarts), optimisation gap of the audited configuration |
