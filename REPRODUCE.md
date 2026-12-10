# Reproducing the results

Every number in the article comes from a file in `results/`, and every file in
`results/` is written by a script in `scripts/`. Nothing is computed by hand or
copied from an earlier run.

## Environment

```
Python 3.10.11 · Windows 11
```

`requirements-lock.txt` pins the versions the results were produced with.
`pyproject.toml` declares ranges so that the package can be installed elsewhere.

```bash
pip install -r requirements-lock.txt
pip install -e ".[dev]"
pytest -q                      # the complete suite
pytest -q -m "not slow"        # without the tests that simulate complete circuits
```

## Data

See `data/README.md`. The scripts read `data/prices_<universe>.csv` and download
the file if it is missing. Exact reproduction requires the snapshot whose
digests are in `data/SHA256SUMS`; a fresh download gives close but not identical
numbers, because the vendor recomputes adjusted prices.

## Checking the article against the stored results

This needs no data and takes seconds.

```bash
python scripts/report_revision_r1.py     # prints figures quoted in the article from results/
python scripts/make_figures.py --from-results   # regenerates figures/ from results/
```

## Regenerating the results

Scripts write into `results/`. Run them in a copy of the repository if you want
to compare your output with the stored files.

### The three batteries

They are sequential because they share the configuration ledger and the declared
thresholds.

```bash
bash scripts/run_all.sh        # inherited universes: backtests, permutations, budget, noise control, ansatz sweep
bash scripts/run_all_2.sh      # sector universe, permutation tests, ledger, final analysis
bash scripts/run_all_3.sh      # 32-asset universe
```

Each step writes its own log in `logs/`.

| Battery | Approximate time |
|---|--:|
| `run_all.sh` | 11 h (the ansatz sweep simulates circuits) |
| `run_all_2.sh` | 5 h (200 permutations × 21 years) |
| `run_all_3.sh` | 6 h (32 assets) |

Measured on a shared eight-thread machine. The ansatz sweep saves after every
configuration and can be resumed.

### Experiments run on their own

The remaining experiments are not part of a battery. Each script documents its
purpose and arguments in its module docstring, and `results/README.md` maps
every result file to the script that writes it. Where a result exists for more
than one universe, the script was run once per universe with `--universe`.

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
python scripts/run_revision_checks.py
python scripts/run_realised_turnover.py
python scripts/run_buy_and_hold_robustness.py
python scripts/run_finite_shots.py
python scripts/run_sampled_training.py --workers 4
```

`run_reachable_optimum.py`, `run_revision_checks.py`,
`run_realised_turnover.py`, `run_buy_and_hold_robustness.py`,
`run_finite_shots.py` and `run_sampled_training.py` accept `--quick`, which
runs a reduced version in a couple of minutes at most and writes nothing.

## Two places where order matters

**Thresholds are declared before the contrasts they judge.**
`scripts/declare_threshold.py` computes the deflated threshold from series that
already exist and writes it to `results/threshold_<universe>.json`; only then
does `scripts/run_strong_vqa.py` read it. Running them in the opposite order
would turn the contrast into a rationalisation.

**The configuration ledger is built before deflating.**
`scripts/build_ledger.py` counts the grids declared in the scripts, not the
result files, so that it also includes what was run and discarded.

## Verifications worth running separately

```bash
python scripts/verify_backtest_equivalence.py   # circuit against closed form along a backtest
python scripts/check_order_convergence.py       # order-invariance error of the strengthened arm against the number of averaged orders
```

The first is what licenses the use of the closed form in place of circuit
simulation: along a backtest with the optimiser in the loop, the largest
discrepancy in weights is 4.3e-08.

## Manuscript

`docs/manuscript.tex` is the source. `python scripts/port_to_springer.py`
generates the journal version in `docs/springer/`, which needs the Springer
Nature LaTeX template (`sn-jnl.cls` and its `.bst` files, not distributed here)
next to it.
