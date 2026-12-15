# Reproducing the results

Every experimental number in the article comes from a file in `results/`, and
every file in `results/` is written by a script in `scripts/`. Nothing is computed
by hand. The simulator rows and the cosine-control row of Table 1 are not stored:
they are assertions of the test suite.
Two reference values are carried over from the log of an earlier run, which is
not in the repository: the mean correlation 0.2721 and the block threshold
4.0981 at 1,040 configurations. `scripts/run_block_deflation_and_drift.py`
stores them in `results/block_deflation_*.json`, as a record: it recomputes the
mean correlation and asserts that it matches 0.2721, and it computes the block
threshold at the ledger counts it is given (by default the current one), never
at 1,040. No table of the article uses them.

## Environment

```
Python 3.10.11 · Windows 11
```

`requirements-lock.txt` pins every package that `vqaudit` and its development
extras need, including the dependencies of the dependencies, as recorded on
14 December 2026. The packages that the lock committed on 1 September 2026, a
week after the first results, also listed are at the versions given there; the
header of the file says what differs.
`pyproject.toml` declares ranges so that the package can be installed elsewhere.

```bash
pip install -r requirements-lock.txt
pip install -e ".[dev]"
pytest -q                      # the complete suite, 299 tests
pytest -q -m "not slow"        # without the tests that simulate complete circuits
```

## Data

See `data/README.md`. The scripts read `data/prices_<universe>.csv`; if the file
is missing they download it and say so on standard error. Exact reproduction requires the snapshot whose
digests are in `data/SHA256SUMS`; a fresh download gives close but not identical
numbers, because the vendor recomputes adjusted prices.

## Checking the article against the stored results

This needs no data and takes seconds.

```bash
python scripts/report_tables.py           # prints the thirteen tables of the article from results/
python scripts/report_from_results.py     # prints figures quoted in the article from results/
python scripts/make_figures.py --from-results   # regenerates the seven figures of the article from results/
pytest -q tests/test_article_tables.py   # checks every stored cell of those tables against the printed article
pytest -q tests/test_stored_results.py   # checks figures quoted in the article against results/
```

`figures/README.md` lists which figure is which.

## Regenerating the results

The scripts read `data/` and write `results/` at the root of the repository,
wherever they are launched from; the commands below are written for the root.
They overwrite the stored files, so work in a copy if you want to compare your
output with them. The directories are located from the installed `vqaudit`
package: in a copy, install the package from the copy (`pip install -e .`) or
set `PYTHONPATH` to it, otherwise the scripts write into the checkout the
package was installed from.

### The three batteries

They are run in order: the second draws figures from backtests written by the
first, and the third reads the ledger built by the second and merges its rows
into the final-analysis files of the second. None of them declares a threshold: the contrast of the
strengthened arm reads the stored `threshold_<universe>.json`.

```bash
bash scripts/run_all.sh        # inherited universes: backtests, permutations, budget, noise control, ansatz sweep
bash scripts/run_all_2.sh      # sector universe, permutation tests, ledger, final analysis
bash scripts/run_all_3.sh      # 32-asset universe
```

Each step writes its own log in `logs/`, and a step that fails stops its
battery. `scripts/make_figures.py` fails if a figure cannot be drawn because a
result file, a row or a column is missing. The second battery calls it with
`--allow-missing`, because some of the figures read results written by the third
battery or by scripts outside the batteries.

| Battery | Approximate time |
|---|--:|
| `run_all.sh` | 11 h (the ansatz sweep simulates circuits) |
| `run_all_2.sh` | 5 h (200 permutations × 21 years) |
| `run_all_3.sh` | 6 h (32 assets) |

Measured on a shared eight-thread machine. The ansatz sweep saves after every
configuration and can be resumed.

### Experiments run on their own

The remaining experiments are not part of a battery. Each script documents its
purpose and arguments in its module docstring. The defaults of the scripts are
not always the values behind the article: the next section gives, for every
table and figure, the exact command with the arguments that differ.

```bash
python scripts/run_power_analysis.py
python scripts/run_sensitivity.py
python scripts/run_benchmark_robustness.py
python scripts/run_h1_contrast.py
python scripts/run_noise_sweep.py
python scripts/run_ordering_mechanism.py
python scripts/run_position_sweep.py
python scripts/run_size_sweep.py
python scripts/run_effort_sweep.py
python scripts/run_effort_stage2.py
python scripts/run_reachability.py
python scripts/run_reachable_optimum.py
python scripts/run_block_deflation_and_drift.py
python scripts/run_realised_turnover.py
python scripts/run_buy_and_hold_robustness.py
python scripts/run_execution_delay.py
python scripts/run_finite_shots.py
python scripts/run_sampled_training.py --workers 4
```

`run_reachable_optimum.py`, `run_block_deflation_and_drift.py`,
`run_realised_turnover.py`, `run_buy_and_hold_robustness.py`,
`run_execution_delay.py`, `run_finite_shots.py` and `run_sampled_training.py` accept `--quick`, which
runs a reduced version in a couple of minutes at most and writes nothing.

## Where each table and figure comes from

Item numbers are those of the journal version of the article and of its
supplementary file. Commands are run from the root of the repository and are
given with every argument that differs from the default of the script; an
argument that is not shown was left at its default. A script that takes no
arguments is listed bare.

Several scripts choose the first year of the backtest themselves when
`--first-year` is not given (the year of the first date on which every asset
has a price, plus five: 2018 for `u5`, `u10` and `u15`, 2004 for `sector`, 2005
for `broad`; `results/README.md` says how far the first windows of that year
fall short of five years), and others default to a fixed year. The commands below state the year
wherever the default is not the one the article uses.

### Tables of the article

| Article item | Result files | Command |
|---|---|---|
| Table 1, verification of the closed form: simulators | none (assertions in `tests/test_ansatz.py` and `tests/test_noise.py`) | `pytest -q` |
| Table 1, verification of the closed form: backtest, weights and monthly returns (two years, 2019 and 2020, of the 15-asset universe) | `verification_backtest.json` | `python scripts/verify_backtest_equivalence.py` |
| Table 2, fraction of the simplex the readout attains | `reachability_fraction.csv` | `python scripts/run_reachability.py` |
| Table 3, sources of variation: asset ordering | `permtest_u15.csv`, `permtest_sector.csv`, `permtest_broad.csv` | `python scripts/run_permutation_test.py`<br>`python scripts/run_permutation_test.py --universe sector`<br>`python scripts/run_permutation_test.py --universe broad --first-year 2006` |
| Table 3, sources of variation: optimiser budget | `budget_sweep_u15.csv`, `budget_sweep_sector.csv`, `budget_sweep_broad.csv` | `python scripts/run_budget_sweep.py`<br>`python scripts/run_budget_sweep.py --universe sector --first-year 2004`<br>`python scripts/run_budget_sweep.py --universe broad --first-year 2006` |
| Table 3, sources of variation: difference between `1/N` and mean-variance (and the 2.43 of the caption) | `backtest_u15_0bps_2016_2024.csv`, `backtest_u15_0bps_2018_2024.csv`, `backtest_sector_0bps_2004_2024.csv`, `backtest_broad_0bps_2006_2024.csv` | `python scripts/run_backtest.py`<br>`python scripts/run_backtest.py --respect-availability`<br>`python scripts/run_backtest.py --universes sector --respect-availability`<br>`python scripts/run_backtest.py --universes broad --first-year 2006` |
| Table 4, alphabetical ordering against 200 relabellings | `permtest_sector.csv`, `permtest_broad.csv`, `permtest_u15.csv` | as for the ordering row of Table 3 |
| Tables 5, 6 and 7, training cost by budget, by optimiser and initialisation, and over the 126 configurations of each arm | `effort_sweep_sector.csv` | `python scripts/run_effort_sweep.py` |
| Table 8, depolarising noise in the sector universe | `noise_sweep_sector.csv`, `noise_sweep_sector_realised.csv` | `python scripts/run_noise_sweep.py`<br>`python scripts/run_realised_turnover.py` |
| Table 9, finite sampling of the readout | `finite_shots_sector.csv`, `finite_shots_broad.csv` | `python scripts/run_finite_shots.py` |
| Table 10, universe size sweep | `size_sweep_broad.csv` | `python scripts/run_size_sweep.py` |
| Table 11, primary comparisons against `1/N` | `final_analysis_0bps.csv`, `final_analysis_10bps_realised.csv` | `python scripts/build_ledger.py`<br>`python scripts/run_final_analysis.py`<br>`python scripts/run_final_analysis.py --universes broad`<br>`python scripts/run_final_analysis.py --cost-bps 10`<br>`python scripts/run_final_analysis.py --universes broad --cost-bps 10`<br>`python scripts/run_block_deflation_and_drift.py`<br>`python scripts/run_realised_turnover.py` |
| Table 12, training-cost gap against reachability | `reachability_windows_sector.csv` | `python scripts/run_reachability.py` |
| Table 13, decomposition of the training-cost gap | `reachable_optimum_sector.csv` | `python scripts/run_reachable_optimum.py` |

### Figures of the article

| Article item | Result files | Command |
|---|---|---|
| Fig. 1, weights by rebalancing date in the sector universe (`figures/weight_blocks_sector.pdf`) | `weights_sector_budget400.csv` | `python scripts/make_figures.py --from-results` draws it from the stored weights; `python scripts/make_figures.py --universes sector` recomputes the weights from the prices |
| Fig. 2, annual return under 200 permutations, 15-asset universe (`figures/permutation_u15.pdf`) | `permtest_u15.csv`, `backtest_u15_0bps_2018_2024.csv` | `python scripts/make_figures.py --from-results` |
| Fig. 3, optimiser budget, sector universe (`figures/budget_sector.pdf`) | `budget_sweep_sector.csv` | `python scripts/make_figures.py --from-results` |
| Fig. 4, training cost of the 126 configurations per arm (`figures/effort_robustness.pdf`) | `effort_sweep_sector.csv` | `python scripts/make_figures.py --from-results` |
| Fig. 5, depolarising noise in both universes (`figures/noise_collapse_sector.pdf`, `figures/noise_collapse_broad.pdf`) | `noise_sweep_sector.csv`, `noise_sweep_broad.csv` | `python scripts/run_noise_sweep.py`<br>`python scripts/run_noise_sweep.py --universe broad --first-year 2006`<br>`python scripts/make_figures.py --from-results` |
| Fig. 6, nested subsets of the 32-asset universe (`figures/size_scaling.pdf`) | `size_sweep_broad.csv` | `python scripts/make_figures.py --from-results` |

### Supplementary file

| Article item | Result files | Command |
|---|---|---|
| Table S1, composition of the five universes | none (the universes are defined in `vqaudit/data.py`) | — |
| Table S2, factors of the effort sweep | none (the grid is defined in `scripts/run_effort_sweep.py`) | — |
| Section S3, turnover measure | `final_analysis_10bps.csv`, `drift_robustness_10bps.csv`, `final_analysis_10bps_realised.csv` | `python scripts/run_final_analysis.py --cost-bps 10`<br>`python scripts/run_final_analysis.py --universes broad --cost-bps 10`<br>`python scripts/run_block_deflation_and_drift.py`<br>`python scripts/run_realised_turnover.py` |
| Section S3, return within the month | `buy_and_hold_robustness.csv` | `python scripts/run_buy_and_hold_robustness.py` |
| Section S3, execution one trading day later | `execution_delay.csv` | `python scripts/run_execution_delay.py` |

### Figures quoted in the text without a table

| Article item | Result files | Command |
|---|---|---|
| Search accounting: the 2,145 entries of the ledger | `configuration_ledger.json` | `python scripts/build_ledger.py` |
| Deflated threshold, equicorrelated and block-structured, and the effective number of trials | `block_deflation_2145.json` | `python scripts/run_block_deflation_and_drift.py` |
| Effort sweep, second stage: the six paired comparisons of circuit and control | `effort_stage2_sector.csv`, `effort_stage2_series_sector.npz` | `python scripts/run_effort_stage2.py` |
| Depth: the single-seed sweep over layers and entanglers | `ansatz_sweep_sector.csv` | `python scripts/run_ansatz_sweep.py --universe sector --first-year 2004` |
| Depth: the five-seed contrast of the two-layer circuit against its controls, and the seed range of 0.1201 | `h1_runs_sector.csv`, `h1_series_sector.npz` | `python scripts/run_h1_contrast.py` |
| Depolarising noise in the 32-asset universe | `noise_sweep_broad.csv`, `noise_sweep_broad_realised.csv` | `python scripts/run_noise_sweep.py --universe broad --first-year 2006`<br>`python scripts/run_realised_turnover.py` |
| Training on sampled values | `sampled_training_sector.csv`, `sampled_training_broad.csv` | `python scripts/run_sampled_training.py --workers 4` |
| Sensitivity to the bootstrap block length and the HAC bandwidth | `sensitivity_sector.csv` | `python scripts/run_sensitivity.py --universe sector --first-year 2004` |
| Secondary test on the mean monthly return | `secondary_mean_return_realised.csv` | `python scripts/run_realised_turnover.py` |
| Strengthened variational arm against its declared threshold | `threshold_sector.json`, `strong_vqa_sector.csv` | `python scripts/declare_threshold.py --n-configs 725`<br>`python scripts/run_strong_vqa.py` |
| Minimum detectable effect | `power_analysis.csv` | `python scripts/run_power_analysis.py` |
| Order dependence: the alphabetical, grouped and interleaved orders, and the position sweep | `ordering_mechanism_broad.csv`, `position_sweep_broad.csv` | `python scripts/run_ordering_mechanism.py`<br>`python scripts/run_position_sweep.py` |
| Order dependence: the mean l1 distance of 0.7032 of six relisted portfolios from their average | `order_invariance_sector.csv` | `python scripts/check_order_convergence.py` |
| Reachability in the 32-asset universe, twenty-nine windows | `reachability_windows_broad.csv` | `python scripts/run_reachability.py --universe broad --windows 30` |

Four remarks on these commands.

- `run_final_analysis.py` merges its rows into the existing output file,
  replacing only the universes it recomputes, so the four calls of Table 11
  produce two files of 45 rows each. In the 32-asset universe it starts in
  2005, the year the script takes from the data, whereas the backtests, sweeps
  and permutation tests of that universe start in 2006.
- `threshold_sector.json` was declared at a count of 725 configurations (the
  ledger at that date plus the contrast itself) and `threshold_broad.json` at
  968. By default `declare_threshold.py` reads the current ledger; with the
  count of the date, `--n-configs 725` and
  `--universe broad --first-year 2006 --n-configs 968`, it reproduces the two
  stored files exactly.
- `run_reachability.py --universe broad --windows 30` yields twenty-nine
  windows because the first has too few complete observations and is skipped.
  Every call of this script also rewrites `reachability_fraction.csv`.
- `block_deflation_1313.json`, `block_deflation_1917.json` and
  `block_deflation_2045.json` were written by `run_block_deflation_and_drift.py`
  at earlier counts of the ledger; `--n-configs 1313 1917 2045` recomputes them,
  and on the machine that produced them, with the default number of
  linear-algebra threads, the three
  files come out identical. The equicorrelated threshold and the mean
  correlation do not depend on the machine. The block threshold is a Monte
  Carlo quantile over 40,000 draws whose simulation factorises a matrix with
  repeated eigenvalues, so with the same seed it still varies in the second
  decimal with the number of threads: at 2,045 configurations a run limited to
  two threads gave 4.31 where the stored file has 4.32.

### Result files the article does not tabulate

The ledger counts every configuration that was run, including those the article
does not report one by one. Their files are kept so that the count can be
checked: the backtests, permutations, budget sweeps and random-tilt controls of
the inherited universes (`u5`, `u10`, `u15`), the random-tilt controls of the
other two, `ansatz_sweep_u10.csv`, `benchmark_robustness.csv`,
`sensitivity_broad.csv` and `strong_vqa_broad.csv`. `results/README.md` names
the script that writes each one. For the inherited universes over 2016-2024,
`python scripts/run_backtest.py --cost-bps 10` writes the three backtests at
10 bp, and `python scripts/run_permutation.py --universe <name>` and
`python scripts/run_random_tilt.py --universe <name>` write `permutation_<name>.csv`
and `random_tilt_<name>.csv`, and `python scripts/run_budget_sweep.py --universe <name>`
writes `budget_sweep_<name>.csv`; `u15` is the default universe of the three.


## Order of the steps, and one deviation

**A threshold is declared before the contrast it judges.**
`scripts/declare_threshold.py` computes the deflated threshold from series that
already exist and writes it to `results/threshold_<universe>.json`; only then
does `scripts/run_strong_vqa.py` read it. Running them in the opposite order
would turn the contrast into a rationalisation.

The history shows that order for the sector universe only, which is the one
`PRESPECIFICATION_STRONG_VQA.md` governs: the threshold was committed on
25 August 2026 as `results/threshold_declaration.json`, before the
pre-specification, and the contrast later the same day.
`results/threshold_sector.json`, the same declaration under the name the script
writes now, was first committed as `threshold_sectores.json` after the contrast
and renamed on 14 December 2026. The 32-asset universe has no pre-specification of its own. Its threshold
and its contrast were committed together on 1 September 2026, so the history
does not show which was computed first, and `scripts/run_all_3.sh` runs the
contrast without the step that declares the threshold. The article reports the
sector contrast only; that of the 32-asset universe is not a pre-specified test
and the article does not use it.

**The configuration ledger is built before deflating.**
`scripts/build_ledger.py` counts the grids of the experiments, not the result
files, so that it also includes what was run and discarded. The grids are
transcribed by hand in the `GRIDS` table of that script; nothing checks them
against the scripts that run the experiments.

The ledger is therefore not an exact inventory of the stored files, and
comparing the two shows differences in both directions. The `backtest` family
counts 50 series more than are stored: it assumes two ranges of years and two
cost levels for four universes, whereas the sector universe has one range and
the inherited universes have no stored backtest at 10 bp from 2018. Three sets
of series are stored and not counted: the budget sweep of the sector universe
(5), its random-tilt controls (16) and the 20 classical variants of
`benchmark_robustness.csv`. In addition, the `ansatz` family does not count the
`equal_weight` and `max_sharpe` rows of `ansatz_sweep_u10.csv` (2), whereas
`ansatz_sector` counts its own. The differences nearly cancel, 50 against 43, and
the threshold is insensitive to a difference of that size: the equicorrelated
threshold is 3.91 at 1,917 configurations and 3.94 at 2,145.

**The warm start of the effort sweep is not exactly 1/N.** The analysis plan
describes the `uniform` initialisation as a warm start exactly at 1/N. The code
that ran the sweep adds a perturbation of standard deviation 0.001 to the angles
(`vqaudit/optimisers.py`), because at the exact point the gradient with respect
to every angle but the first is zero. The perturbation was in the code when the
sweep was specified and has not changed.

## Verifications worth running separately

```bash
python scripts/verify_backtest_equivalence.py   # circuit against closed form along a backtest
python scripts/check_order_convergence.py       # order-invariance error of the audited circuit and of the strengthened arm
```

The first is what licenses the use of the closed form in place of circuit
simulation: along a backtest with the optimiser in the loop, the largest
discrepancy in weights is 4.3e-08.
