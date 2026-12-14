# Pre-specification of the strong VQA

> Translated into English on 14 December 2026. The text below is a translation; the original Spanish text, as committed before the experiment was run (commit ee0e2a7, 2026-08-25), remains in the history of this repository and is the dated record.

**Frozen before the experiment is run.** The commit that introduces this file is
its timestamp. The thresholds below were computed with
`scripts/declare_threshold.py` using only series that already existed, and are
in `results/threshold_declaration.json`.

## Why it exists

A reasonable reviewer will ask whether the construction fails because it is
badly configured. This experiment answers: the four weaknesses that the analysis
itself identified are corrected, and the result is tested against a threshold
declared in advance.

It is **a single configuration**, not a search. Searching until one that wins is
found is exactly what this work denounces, and doing it here would invalidate
it.

## The strategy, fixed

| Correction | Value | Reason, declared before measuring |
|---|---|---|
| Invariance to the order | average over **64** random orders | The standard VQA has an L1 error of 0.7032 over a maximum of 1.78. With 64 orders it falls to 0.0784, 89% less |
| Budget | **400** Adam steps | The sweep shows the cost saturating towards 400; the usual 100 fall short |
| Covariance | **Ledoit-Wolf** | The standard construction gives shrinkage to the classical arm and the raw covariance to the quantum one. It is a confounder that harms the quantum arm |
| Restarts | **2** per order, chosen by **training** cost | Legitimate optimisation. Selecting by out-of-sample result would be the error that this work denounces |

Everything else is identical to the rest of the study: monthly rebalancing, a
five-year window, geometric compounding within the month.

## Where it is evaluated

**Sector universe**, the nine SPDRs, **2004–2024**, **252 months**. This one is
chosen, and not those of the article, for a declared reason: it has no
survivorship bias and triples the sample. Evaluating the best version of the
method on the universe that contains NVDA would prove nothing.

## Primary metric and threshold

**Sharpe difference against 1/N, statistic of Ledoit-Wolf (2008).**

| | value |
|---|--:|
| Mean correlation between configurations | 0.6074 |
| Configurations accounted for | **725** |
| Independent equivalent | 23.5 |
| Undeflated threshold (5%) | z = 1.6449 |
| **Deflated threshold (5%)** | **z = 3.3104** |

The strong VQA counts as a win **if and only if its statistic exceeds 3.3104**.

The complete count of the project is used, and not only that of this comparison,
because the design of the strong VQA is informed by everything explored before.
Pretending that it is an isolated test would understate the search.

## What is reported whatever happens

1. The observed statistic and whether it exceeds the threshold.
2. The comparison against the five classical competitors, not only against 1/N.
3. The error of invariance to the order that **remains** after averaging,
   because 64 orders are not n!.
4. The computational cost against the classical competitors.

## What would make the main result of the work false

If the strong VQA exceeds 3.3104 on the clean universe, then the construction
**does** contribute something once well configured, and the conclusion of the
article would go from "it contributes nothing" to "it contributes nothing as
used in the literature, but it does when corrected in this way". It would be a
better result and would be reported as such.

It is also declared that the structural argument (the closed-form identity and
the simplex argument) **does not depend on this experiment**. A strong VQA that
won would still have no expressivity advantage: it would still be a
reparametrisation of the simplex. What would change is whether that particular
reparametrisation is a useful inductive bias.

## What will NOT be done

- No other values of the four corrections will be tried. They are fixed above.
- The universe will not be changed if the result is not liked.
- Neither the primary metric nor the threshold will be changed after looking.
- If the result falls between 1.6449 and 3.3104 it will be reported exactly so:
  significant uncorrected, not significant after accounting for the search.
