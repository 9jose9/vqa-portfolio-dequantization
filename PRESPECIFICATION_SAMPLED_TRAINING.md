# Pre-specification: training under sampling noise

**Frozen before the experiment is run.** The commit that introduces this file is
its timestamp. If this file and `results/sampled_training_*.csv` enter the same
commit, the pre-specification does not hold and the analysis must be reported as
exploratory.

Written on 2026-12-09, during the major revision at *Quantum Machine
Intelligence*. It extends the analysis of `PRESPECIFICATION_FINITE_SHOTS.md`,
whose results were known when this file was written. No run of the present
experiment, complete or partial, had been made.

## Why it exists

The finite-shot analysis sampled the readout only: the angles were trained on
exact expectation values and the shots entered when the trained circuit was
read. It found that the portfolio stays close to `1/N` under strong depolarising
noise, that the Sharpe ratio does not register sampling, and that realised
turnover rises above that of equal weight at low shot counts. On a device the
optimiser sees sampled values as well. The question here is narrow: **do those
three findings change when the angles are also trained on sampled expectation
values?**

## What changes and what does not

The audited optimiser takes central finite differences of the cost with a step
of `1e-6`. On a sampled objective that estimate is dominated by sampling error,
so the gradient estimator is replaced and nothing else is.

**Gradient.** The cost is `f(w(z))`, with `z` the vector of expectation values,
`w` the weight map of the article and `f` the negative in-sample Sharpe ratio.
By the chain rule

    d cost / d theta_i  =  sum_k  (d f(w(z)) / d z_k) * (d z_k / d theta_i) .

The second factor is obtained with the parameter-shift rule, which is exact for
`R_Y` rotations and remains exact under the single-qubit depolarising channel
used here, because the channel is linear:

    d z_k / d theta_i  =  ( z_k(theta + pi/2 e_i) - z_k(theta - pi/2 e_i) ) / 2 .

Each of the `2n` shifted evaluations is estimated from `S` shots. The first
factor is a derivative of a classical function. It is evaluated at an estimate
of `z(theta)` from a further `S` shots, by the same central difference with step
`1e-6` that the audited optimiser uses, applied to the classical function only.
One step therefore uses `2n + 1` sampled evaluations of the circuit, the same
number of evaluations per step as the audited optimiser, and `(2n + 1) S` shots.
The estimate of the gradient is consistent and not unbiased, because `f(w(z))`
is not linear in `z`.

**Unchanged.** Adam with 100 steps and step size 0.01, the `randn`
initialisation with seed 42 at every rebalancing date, the sample covariance,
the weight map, and the backtest engine as in the finite-shot analysis: no cost,
realised turnover measured against the drifted portfolio with holdings carried
across years, and the return within the month computed as in the rest of the
article.

**Readout.** After the last step the trained circuit is read once from `S` fresh
shots, and the weights come from that estimate. One rebalance therefore uses
`(100 (2n + 1) + 1) S` shots. There is a single allocation rule and it is not
swept.

## How the shots are drawn

The estimate of `z` from `S` shots depends on the shots only through the number
of shots in which each measured bit is 1. With `x_i ~ Bernoulli(q_i)` the
independent bits before the chain and `b_k = x_1 xor ... xor x_k`, the count
`N_k` of shots with `b_k = 1` is a Markov chain over the qubits:

    N_1 ~ Binomial(S, q_1),
    N_k = Binomial(N_{k-1}, 1 - q_k) + Binomial(S - N_{k-1}, q_k),

and `z_k = 1 - 2 N_k / S`. This draws the estimates with exactly the joint
distribution of `vqaudit.shots.sample_readout` at a cost that does not depend on
`S`. `tests/` must check it against the closed-form mean and covariance of the
article and against the shot-by-shot sampler.

## Design

| Factor | Levels |
|---|---|
| Universe | sector (9 assets, 2004-2024) and 32-asset (2006-2024) |
| Depolarising noise `p` | 0, 0.40 |
| Shots `S` per evaluation | 1,024, 4,096 |
| Repetitions | 16 independent realisations of the sampling |

That is `2 x 2 x 2 x 16 = 64` backtests per universe, 128 in all. Each
repetition is a complete backtest in which every rebalancing date is trained and
read with fresh shots. The generator of repetition `r` is
`numpy.random.default_rng([2027, universe, noise level, S, r])`, with the
universe and the noise level given by their position in the lists above.

Recorded for each backtest: the closeness-to-equal-weight statistic averaged
over the rebalancing dates, realised turnover averaged over every rebalance but
the first, the aggregate Sharpe ratio, and the mean `l1` distance between the
weights and those of the configuration trained and read exactly.

Two references are taken from `results/finite_shots_<universe>.csv` and are not
recomputed: the backtest trained and read exactly, and the mean over sixteen
repetitions of the backtest trained exactly and read from `S` shots, at the same
`p` and `S`. The difference between the present experiment and the second
reference is the effect of training on sampled values. Before the sweep, the
script must reproduce the first reference from the exact gradient and check that
the parameter-shift estimate converges to the exact gradient as `S` grows.

## Predictions

Each is judged on the mean over the 16 repetitions, in every cell named. A
prediction that fails in one cell has failed.

1. **Under strong depolarising noise the portfolio is still close to `1/N`.** At
   `p = 0.40` the mean closeness statistic is at least 0.90, in both universes
   and at both shot levels.
2. **Training on sampled values adds trading.** In all eight cells the mean
   realised turnover is not below that of the readout-only reference at the same
   `p` and `S`.
3. **More shots, less trading.** In both universes and at both noise levels the
   mean realised turnover is lower at 4,096 shots than at 1,024.
4. **The Sharpe ratio still does not register it under strong noise.** At
   `p = 0.40` the mean aggregate Sharpe ratio is within 0.02 of the exact one,
   in both universes and at both shot levels.

No prediction is made about the Sharpe ratio at `p = 0`. We do not know what to
expect there, and the figure is reported as measured.

## What would change the article

If the four predictions hold, the finite-shot paragraph of the noise section
stands and gains the size of the additional turnover; the item "Training under
sampling noise" leaves the list of next steps. If prediction 1 or 4 fails, the
failure mode of that section does not survive training on a device at these shot
counts, and the article must say so. In either case the analysis remains
limited: one gradient estimator, one allocation rule, two shot levels, and no
hardware.

## Accounting

Each of the 128 backtests produces a return series comparable with `1/N`. All of
them are entered in the configuration ledger before the deflated threshold is
recomputed.

## Outputs

- `results/sampled_training_<universe>.csv`: one row per noise level, shot level
  and repetition.
- `scripts/run_sampled_training.py`, with a `--quick` mode that writes nothing.
