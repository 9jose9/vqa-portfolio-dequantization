# Pre-specification: finite sampling of the readout

**Frozen before the experiment is run.** The commit that introduces this file is
its timestamp. If this file and `results/finite_shots_*.csv` enter the same
commit, the pre-specification does not hold and the analysis must be reported as
exploratory.

Written on 2026-12-08, during the major revision at *Quantum Machine
Intelligence*. It answers a request by one reviewer.

## Why it exists

The noise section of the article shows that under depolarising noise the
portfolio of the construction moves toward equal weighting while its Sharpe
ratio changes little, and draws from it a failure mode: an experiment could
report a working method with low turnover whose portfolio is almost exactly
`1/N`. Every figure in that section is computed from exact expectation values.
A device returns estimates from a finite number of shots. The reviewer asks for
a limited finite-shot analysis of that finding.

The question is therefore narrow: **does the movement toward `1/N`, and the low
turnover that goes with it, survive when the readout is estimated from a finite
number of shots?** With exact expectation values a fully depolarised readout
returns `1/N` exactly. With `S` shots it returns `1/N` plus an error of order
`1/sqrt(S)`, so sampling may put a floor under how close the portfolio gets and
under how little it trades.

## What is and is not sampled

Sampling enters the **readout only**. The angles are those of the audited
configuration (100 Adam steps at 0.01 from `randn`, seed 42, sample covariance),
trained at each rebalancing date on the exact readout with the depolarising
contraction of the noise level in question, exactly as in
`scripts/run_noise_sweep.py`. Training under sampling noise is **not** studied:
the audited optimiser takes finite-difference gradients with a step of `1e-6`,
which is meaningless on a sampled objective, and replacing it would be a
different experiment. The article must say so.

## How a shot is drawn

For this circuit sampling is exact and needs no simulator. Before the CNOT chain
the qubits are independent, and qubit `i` reads 1 with probability
`q_i = (1 - lambda cos(theta_i)) / 2`, where `lambda = 1 - 4p/3` is the
contraction of the single-qubit depolarising channel of strength `p` placed after
each rotation (`lambda = 1` without noise). The chain turns the measured bit of
qubit `k` into the parity of the first `k` of those bits. One shot is therefore:
draw `x_i ~ Bernoulli(q_i)` independently, and set `b_k = x_1 xor ... xor x_k`.
All `n` observables are read from the same shots. The estimate is
`z_k = 1 - 2 mean(b_k)` over `S` shots, and the weights are obtained from it with
the same map as everywhere else (`vqaudit.weights.expvals_to_weights`).

The expectation of the estimate is the closed form of the article,
`lambda^k prod_{i<=k} cos(theta_i)`. Its covariance also has a closed form, which
is derived and tested as part of this analysis: for `j <= k`,

    Cov(z_j, z_k) = ( prod_{j<i<=k} lambda cos(theta_i)  -  E[z_j] E[z_k] ) / S .

`tests/` must check the sampler against both, and against the exact output
distribution of a small circuit.

## Design

| Factor | Levels |
|---|---|
| Universe | sector (9 assets, 2004-2024) and 32-asset (2006-2024), the two of the noise sweep |
| Depolarising noise `p` | 0, 0.05, 0.40 |
| Shots `S` per rebalance | 256, 1,024, 4,096, 16,384 |
| Repetitions | 16 independent realisations of the sampling |

That is `2 x 3 x 4 x 16 = 384` backtests. Each repetition is a complete backtest
with fresh shots at every rebalancing date. The generator of repetition `r` is
`numpy.random.default_rng([2026, universe, noise level, S, r])`, with the
universe and the noise level given by their position in the lists above.

Each backtest uses the engine as in the noise sweep: no cost, and the return
within the month computed as in the rest of the article. Recorded for each:

- the closeness-to-equal-weight statistic of the article, averaged over the
  rebalancing dates;
- realised turnover, measured against the drifted portfolio with holdings
  carried across years, averaged over every rebalance but the first;
- the aggregate Sharpe ratio;
- the mean `l1` distance between the sampled weights and the exact ones.

The reference for each universe and noise level is the backtest with exact
expectation values, which must reproduce `results/noise_sweep_<universe>.csv`,
and the equal-weight portfolio.

## Predictions

Each is judged on the mean over the 16 repetitions, separately in each universe.

1. **Without depolarising noise, sampling does not move the portfolio toward
   `1/N`.** At `p = 0` the mean closeness statistic at every shot level is not
   above the exact value by more than 0.005.
2. **Under strong depolarising noise, sampling keeps the portfolio away from
   `1/N`.** At `p = 0.40` the mean closeness statistic is below the exact value
   at every shot level and increases with the number of shots.
3. **Sampling adds trading.** At each noise level the mean realised turnover
   falls as the number of shots grows, and at `p = 0.40` it is above that of the
   equal-weight portfolio at every shot level.
4. **The Sharpe ratio is not informative about any of this.** At each noise
   level the mean aggregate Sharpe ratio at 4,096 shots and at 16,384 shots is
   within 0.02 of the exact one.

Whatever comes out is reported, prediction by prediction. A prediction that
fails in one universe has failed.

## What would change the article

If predictions 2 and 3 hold, the failure mode of the noise section has to be
qualified: on a device with finite shots the portfolio does not become "almost
exactly `1/N`" and its turnover does not fall to that of equal weight, and the
article must give the size of both effects at the shot counts tested. If they
fail, the section stands as written and the article says that sampling at these
shot counts does not alter it.

## Accounting

Each of the 384 backtests produces a return series comparable with `1/N`. All of
them are entered in the configuration ledger before the deflated threshold is
recomputed.

## Outputs

- `results/finite_shots_<universe>.csv`: one row per noise level, shot level and
  repetition, plus the exact and equal-weight references.
- `scripts/run_finite_shots.py`, with a `--quick` mode that writes nothing.
