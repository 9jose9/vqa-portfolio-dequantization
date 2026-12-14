# Pre-specification: the optimum over the reachable set

> Translated into English on 14 December 2026. The text below is a translation; the original Spanish text, as committed before the experiment was run (commit a835289, 2026-12-03), remains in the history of this repository and is the dated record.

**Frozen before the experiment is run.** The commit that introduces this file is
its timestamp. If this file and `results/reachable_optimum_sector.csv` enter
the same commit, the pre-specification does not hold and the analysis must be
reported as exploratory.

Written on 2026-12-03, during the major revision at *Quantum Machine
Intelligence*. It answers an objection shared by three reviewers.

## Why it exists

The table of reachability by windows (`results/reachability_windows_sector.csv`)
compares the training cost of the circuit with the optimum of the classical
control, and classifies each window according to whether that optimum is
reachable. The submitted manuscript concluded from it that "what separates the
arms is reach, not conditioning".

The reviewers point out, rightly, that the table does not establish this. That
the optimum of the control is unreachable does not say how close the training of
the circuit comes to **the best portfolio that the circuit can in fact
represent**. The observed gap may be all representation, all search, or a
mixture. Separating them requires the minimum of the cost over the reachable
set, computed by a route that does not involve training the circuit.

## What is computed

For each window, with annualised mean `mu` and covariance `Sigma`:

| symbol | what it is | how it is obtained |
|---|---|---|
| `C*` | optimal cost over the whole simplex | convex program (homogenised maximum Sharpe) |
| `R*` | optimal cost over the reachable set, with the alphabetical order | enumeration of the `2^9 = 512` sign patterns; in each one, a convex quadratic program. `vqaudit/reach_optimum.py` |
| `T_NM` | best cost of the circuit in 25 restarts of Nelder–Mead | **already computed**, column `circuit_cost` of the existing CSV; it is not recomputed |
| `T_aud` | cost of the audited configuration | 100 Adam steps at 0.01 from `randn`, seeds 42, 0, 1, 2, 3; the mean and each seed are reported |

The cost is the negative of the in-sample Sharpe ratio, as in the rest of the
work. Two quantities follow from it, both non-negative by construction:

- **representation gap** `= R* − C*`. It does not depend on any optimiser.
- **optimisation gap** `= T − R*`. It depends on the optimiser; it is computed
  for `T_NM` and for `T_aud`.

`R*` is bounded on both sides: from below because each piece is a convex program
and all of them are enumerated, and from above because the module returns the
angles that realise it and the cost is evaluated with the closed form of the
circuit at those angles. The lower bound holds up to the tolerance of the
solver; it is not a formal certificate.

## The design, fixed

| decision | value | reason |
|---|---|---|
| Universe | **sector**, 9 assets | the only one of the two universes of the table where the enumeration is feasible; with 32 assets there would be `2^32` programs |
| Windows | the **same 40** as in the existing CSV | same construction (`windows` of `scripts/run_reachability.py`), same estimator (sample covariance) |
| Order of the assets | alphabetical | that of the whole study |
| Solver | CLARABEL; it is repeated with OSQP and the maximum difference is reported | two independent solvers instead of trusting one |
| Equality of costs | **1e-6** | well above the tolerance of the solver (~1e-8) and two orders below the median gap already observed (0.0030) |
| Windows with no `mu_i > 0` | they are excluded and their number is counted | the homogenised program requires a positive Sharpe ratio |

The 32-asset universe **is not analysed**. The enumeration will not be replaced
by a heuristic: a heuristic would give another upper bound, which is precisely
what we already have.

## What has already been seen, declared

This experiment is specified before it is run, but **not blind**. The same forty
windows have already been analysed, and `T_NM`, the optimum of the control by
Nelder–Mead and the classification (6 reachable, 34 not) are known. It is also
known, from the effort sweep, that with the audited budget the best cost of the
circuit is −0.9010 against −0.9397 with ten times the budget and −0.9495 for the
control. The predictions below rest on those data.

What has **never** been computed on real data is `R*`, nor `C*` by convex
program, nor `T_aud` on these windows. The code has been tested only on
synthetic problems (`tests/test_reach_optimum.py`).

## Predictions, declared before measuring

- **H-A (the search finds the reachable optimum).** `|T_NM − R*| ≤ 1e-6` in all
  40 windows. That is: with 25 restarts of Nelder–Mead, the whole gap against
  the control is one of representation.
- **H-B (the audited configuration does not find it).** In the majority of the
  windows with a positive representation gap, the optimisation gap of `T_aud` is
  **larger** than the representation gap. That is: with 100 Adam steps, what
  most separates the circuit from the control is the optimisation budget, not
  reach.
- **H-C (the control by Nelder–Mead was well solved).** The optimum of the
  control already stored agrees with `C*` to within 1e-6 in all 40 windows.

## What would make each one false, and what changes in the article

- **If H-A holds**, the sentence "the gap of the table is one of representation"
  is supported for that table (best of 25 restarts), with a computed value and
  not with a bound. If it **fails** in some window, in that window there is a
  part of the gap that is due to search, how much is reported, and the statement
  is weakened accordingly.
- **If H-B holds**, the article must say that for the configuration that is
  audited the dominant limitation is one of optimisation, and that the
  representation gap is a lower bound that no optimiser removes but that here it
  is the smaller of the two. That **contradicts** the sentence of the submitted
  manuscript, and it is the reading that R2 and R4 suspected. If it **fails**,
  representation dominates with the audited budget as well.
- **If H-C fails**, the reachable/unreachable classification of the existing CSV
  was made on a badly solved optimum in those windows and has to be redone with
  `C*`.

All three outcomes are reported. None is omitted for being uncomfortable.

## Secondary analysis, descriptive

Stability of the classification (requested by R4): number of windows whose
optimum `C*` is reachable with the final tolerance of `is_reachable` at 1e-12,
1e-9 (that of the article), 1e-6 and 1e-3. The whole table is reported. In
addition, per window: number of assets with weight in `C*` and in `R*`, and L1
distance between the two portfolios.

## What will NOT be done

- No windows, universes or orders will be added after seeing the results.
- The equality threshold of 1e-6 will not be changed.
- `T_NM` will not be replaced by a longer search if H-A fails: the failure is
  reported. A larger search, if one is made, will be a later analysis labelled
  as such.
- It does not enter the configuration ledger: it produces no return series
  comparable with 1/N, only training costs.

## How it is run

```
python scripts/run_reachable_optimum.py
```

Interpreter: the global Python 3.10.11, with cvxpy 1.7.5 and numpy 2.2.6; the
project's virtual environment does not have cvxpy. Before the full run, `--quick` is
launched, which goes through the first two windows and writes nothing, only to
check that the code runs on real data.

Estimated time: about 20 seconds per window (512 programs with each solver), of
the order of a quarter of an hour in total. Output:
`results/reachable_optimum_sector.csv`, one row per window.
