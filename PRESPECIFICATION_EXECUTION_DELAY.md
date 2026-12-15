# Pre-specification: trading one day after the estimation window closes

**Frozen before the experiment is run.** The commit that introduces this file is
its timestamp. If this file and `results/execution_delay.csv` enter the same
commit, the pre-specification does not hold and the analysis must be reported as
exploratory.

Written on 2026-12-15, during the major revision at *Quantum Machine
Intelligence*. One reviewer asked for the sequence of estimation, trading and
returns to be documented; checking the text against the code for that purpose
showed that they differ. The results of the final analysis were known when this
file was written. No run of the present experiment, complete or partial, had
been made, and the engine option it needs did not exist.

## Why it exists

The revised article says that rebalancing takes place on the first trading day
of each month, with weights estimated on prices up to the last trading day of
the previous month. The engine credits the new portfolio with the return of that
first trading day, which is measured from the previous close. The portfolio is
therefore bought, in effect, at the last close of the previous month: the same
close that ends the estimation window.

No weight uses information from the month in which it is held, so this is not
look-ahead in the estimation. It does assume that a portfolio can be computed
from a closing price and bought at that same price. The assumption is the same
for every arm, including `1/N`, but the arms do not hold the same assets, so it
need not cancel in the comparisons.

The text is corrected whatever this experiment gives. The question here is
whether the assumption matters: **do the conclusions of the final analysis change
when the portfolio is bought one trading day later?**

## What changes and what does not

With the delay, the weights are the same, estimated on the same window. They are
bought at the close of the first trading day of the month and held until the
close of the first trading day of the next month. The return of the first trading
day belongs to the portfolio of the previous month.

Two months are affected by the ends of the sample. The first trading day of the
first month of the backtest has no earlier portfolio and is not counted. The
last month ends at the last price of the snapshot, 30 December 2024, as it does
without the delay. The number of months does not change.

Everything else is as in the final analysis: universes, years, arms, seeds,
optimiser, daily compounding at the target weights, tests, bootstrap settings and
Holm by universe. At 10 bp the cost is charged on realised turnover, with the
portfolio drifting between the delayed dates and holdings carried across years.

## Design

| Factor | Levels |
|---|---|
| Universe | the five of the final analysis, over the same years |
| Arms | the five classical methods, `1/N` among them, and the five seeds of the circuit |
| Cost | 0 bp, and 10 bp on realised turnover |
| Execution | at the close that ends the window (stored analysis) and one trading day later |

The delayed half is new: `5 x 10 x 2 = 100` backtests. Only a delay of one day is
run. No other delay will be added after seeing the results.

The script must first reproduce, without the delay, the statistics stored in
`results/final_analysis_0bps.csv` and `results/final_analysis_10bps_realised.csv`.
A test must check that the engine without the option gives the same returns as
before, and that with it the returns are those of the dates stated above.

## Predictions

Each is judged on all five universes and both cost levels. A prediction that
fails in one of them has failed.

1. **No quantum arm survives Holm.** The closest case known beforehand is seed 42
   in the 32-asset universe at 0 bp, with `p = 0.0080` against a Holm threshold
   of `0.00625`. It is close enough for this prediction to fail.
2. **The set of Holm rejections does not change**: risk parity in the sector
   universe and nothing else.
3. **The largest statistic stays below the deflated threshold**, which is 3.94
   at the new count of the ledger. Without the delay it is 3.12.
4. **The comparisons move little**: no annualised Sharpe difference against `1/N`
   changes by more than 0.05. The figure is a judgement, not a calculation; the
   only reference is the change in the return computation within the month, which
   moved no difference by more than 0.019.

## What would change the article

The four predictions are reported one by one, with the figures, in the
supplementary section on the backtest engine. If the first, the second or the
third fails, the result is reported in the body of the article, next to the
table of primary comparisons, and the statement that no quantum variant survives
the correction is qualified accordingly. The stored analysis remains the primary
one in either case, because it was declared first; the delayed one is not
promoted if it turns out more favourable to any conclusion.

## Accounting

Each of the 100 delayed backtests produces a return series comparable with
`1/N`. All are entered in the configuration ledger, which goes from 2,045 to
2,145, and the deflated thresholds are recomputed at that count.

## Outputs

- `results/execution_delay.csv`: one row per universe, arm, cost level and
  execution.
- `scripts/run_execution_delay.py`, with a `--quick` mode that writes nothing.
