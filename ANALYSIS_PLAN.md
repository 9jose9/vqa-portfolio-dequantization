# Analysis plan, frozen before the full battery

> Translated into English on 14 December 2026. The text below is a translation; the original Spanish text, as committed before the experiments it governs (commit c7751b5, 2026-08-24; addendum and universe-size sweep in commit cc63a52, 2026-09-02; effort sweep in commit ce7d4ec, 2026-09-02), remains in the history of this repository and is the dated record.

This work audits a result of our own. That is exactly the situation in which it
is easiest to fool oneself, so it is worth fixing in advance what will count as
evidence and what will not. The commit that introduces this file is its
timestamp.

It is not a pre-registration in the strict sense —part of the evidence has
already been collected, and which part is declared— but a commitment about the
remaining analysis.

## 1. What had already been measured before writing this

It is declared explicitly so that it is not mistaken for prediction:

- The identity `⟨Z_k⟩ = ∏_{i≤k} cos θ_i`, verified against the state-vector
  simulator up to fifteen qubits.
- That the resulting portfolio covers between 78% and 85% of the way to 1/N in
  the three universes.
- That in the 2016–2024 backtest the VQA does not beat 1/N in aggregate Sharpe
  in any of the three universes.
- That 2022 gives −6.68% for the VQA and −6.51% for 1/N.

These findings **motivate** the work. They are not counted again as if they
were independent confirmations.

## 2. Hypotheses, declared before running the battery

**H1 (structural).** No circuit with per-qubit readout will beat a classical
control with the same optimiser, the same budget and the same number of
parameters, beyond what is to be expected by chance. It is tested in
`run_ansatz_sweep`.

**H2 (mechanism).** The proximity to 1/N comes from the optimisation stopping
before the optimum. Prediction: as the budget increases, the equal-weight
fraction **falls monotonically** and the out-of-sample Sharpe **worsens**. It is
tested in `run_budget_sweep`.

**H3 (arbitrariness).** The dispersion of results produced by permuting the
order of the assets will be **comparable to or larger than** the difference
between the VQA and its competitors. It is tested in `run_permutation`.

**H4 (empirical).** The VQA does not beat 1/N with a correction for multiple
comparisons, in any universe and at any cost level. It is tested in
`run_backtest`.

It is declared that **H2 may turn out to be false** without the work losing
value: if more budget does not destroy the advantage, the explanation by
under-optimisation is refuted and another would have to be sought, which would
be reported as such. H1 and H3 are the ones that support the conclusion.

## 3. What would make this work false

The thesis falls if any of these things happens:

1. Some circuit consistently beats **both** classical controls with matched
   budget and parameters, surviving Holm-Bonferroni.
2. The advantage of the VQA over 1/N survives the multiple correction in the
   three universes and at 10 bp of cost.
3. The dispersion under permutation turns out to be negligible against the
   difference between strategies, in which case the order of the assets would
   be irrelevant and H3 would be false.

None of the three is considered so improbable *a priori* as not to deserve the
measurement. The second in particular is still alive: the VQA obtains a higher
mean return than 1/N in the three universes, and loses only in Sharpe.

## 4. Analysis decisions, fixed now

| Decision | Value | Why |
|---|---|---|
| Primary metric | Aggregate Sharpe over all months | It is the function the VQA optimises explicitly. Judging it by another would be changing its objective |
| Secondary metrics | Mean annual return, turnover, maximum drawdown | The audited article rests its thesis on turnover and downside protection |
| Test | Paired on monthly returns | All strategies see the same windows and the same months |
| Multiple correction | Holm-Bonferroni by family = universe | The article narrates the best of thirty cells without correcting |
| Intervals | Stationary bootstrap, mean block 6 | Monthly returns are autocorrelated |
| Level | 0.05 | — |
| Costs | 0 and 10 bp | 0 replicates the original; 10 bp is what the group itself uses in its other work |
| VQA seeds | 42, 0, 1, 2, 3 | The original uses only 42 and reports no variance |
| Years | All with a complete window | The original reports five chosen ones |

## 5. What will NOT be done

- **The VQA will not be tuned to win or to lose.** The default arm reproduces
  the article: 100 steps, step size 0.01, seed 42, covariance without shrinkage.
  The variations are declared axes of the experiment, not a search.
- **The primary metric will not be changed after seeing the results.**
- **The universe of assets will not be enlarged.** The three sets are those of
  the audited article, with their survivorship bias included, which is reported
  as a limitation instead of being corrected. Correcting it would change the
  object of study.
- **No isolated year will be reported as a result.** The standard error of the
  Sharpe with twelve observations is of the order of one, and that is reported.

## 6. Accounting of configurations

The full battery evaluates: 3 universes × (5 classical competitors + 5 VQA
seeds) for `run_backtest`, plus 5 budgets, plus 9 layer/entangler combinations,
plus 2 classical controls, plus 30 permutations. The Holm correction is applied
by family within each universe, and the number of configurations is reported in
full even though not all of them enter the same test.

---

# Addendum of deviations, 2026-09-02

The body above stays **as it was frozen**. Rewriting it would destroy the only
thing that gives it value, which is its timestamp. What follows records where
the work departed from what was planned, with the reason and the direction of
the effect.

## 1. The universe was enlarged, and the plan said it would not be

Section 5 declares: "The universe of assets will not be enlarged. The three
sets are those of the audited article". Two were added:

- **sector**: the nine sector SPDRs, 2004–2024, 252 months.
- **broad**: 32 country and sector ETFs, 2006–2024, 228 months.

**Reason.** The three original universes were written in 2025 and contain NVDA.
Section 5 justified not correcting that bias by saying that correcting it would
change the object of study, and that was an error of reasoning: it keeps the
object and adds the control that says whether the mechanism depends on that
universe or belongs to the method. Without the clean universes, section 9 of
`findings.md` —where H2 behaves the opposite way to u15— would not exist.

**Direction of the effect.** Against the method, not in its favour. In sector
and broad the VQA performs worse in relative terms than in u15, and in broad
it falls below the two main classical arms. Enlarging was not looking for a
universe where it won: it was finding two where it loses more. A deviation that
had gone in the other direction would require much more justification than this
one.

## 2. H2 does not have the sign that was predicted, and the sign depends on the universe

The plan declared that H2 could turn out to be false without the work losing
value, and it is reported so. What was not foreseen is that **the sign would
depend on the universe**: it holds in sector and fails in u15 and broad. The
property that decides it has not been identified. It is reported as a loose
end, not as a finding.

## 3. Holm was declared on the primary metric and for months was applied to the secondary one

The table of section 4 fixes the aggregate Sharpe as primary and Holm by family
as the correction. `holm_bonferroni` was only invoked on the p-values of the
difference in mean return. Corrected; `findings.md` §16 has the result. None of
the twenty-five VQA arms survives.

## 4. The accounting of configurations grew from 725 to 1,040

Section 6 listed the planned battery. The project ran more: two new universes,
the formal permutation test, the strong VQA, the noise sweep, the ordering
mechanism and the ansatz sweep on the clean universe. All are in
`results/configuration_ledger.json` with their family. Adding configurations
**raises** the deflated threshold —from z = 3.3104 to z = 3.7455— so that
declaring them can only harm a claim of advantage. No test already reported
changes sign.

## 5. What did NOT deviate

The primary metric has not changed at any time. The default arm is still 100
steps, step size 0.01, seed 42 and covariance without shrinkage. No arm has been
tuned to win or to lose. And no isolated year is reported as a result.

---

# Pre-specification of the size sweep, 2026-09-02

**Frozen before running it.** The commit that introduces this section is its
timestamp. If this section and the results enter in the same commit, the
pre-specification **does not hold** and it must be reported as an exploratory
analysis.

## Why it exists

The question is whether the VQA improves its relative position in universes of
another size. It is legitimate and it is open, but it has exactly the form of
the error this work denounces: sweeping a dimension until the cell that wins is
found and narrating that one. It is tested with a declared prediction and
reporting all the cells.

What there is today **is not** a size test: there are five universes that
differ in size *and* in period, asset class and survivorship bias. The fraction
towards 1/N goes 0.81 (n=15), 0.59 (n=9) and 0.55 (n=32), which is not even
monotonic, because it measures not `n` but five things at once.

## The design, fixed

| decision | value | reason |
|---|---|---|
| Base universe | **broad**, 32 assets, 2006-2024 | clean, and the only one with enough assets for large subsets |
| Sizes | **4, 8, 12, 16, 20, 24, 28, 32** | |
| Subsets | **5 per size, nested** within each draw | nesting reduces the variance between sizes and isolates `n` |
| Order within the subset | **alphabetical** | it is the convention of the vendor; keeping it avoids confounding size with order |
| VQA seed | **one per draw**, from the declared list 42, 0, 1, 2, 3 | the mean per size averages subset noise and initialisation noise at once, with 40 runs instead of 200 |
| Arms | vqa (budget 100) and the five classical ones | |
| Metrics | Aggregate Sharpe, fraction towards 1/N, turnover | |

## Prediction, declared before measuring

It is derived from the scaling law already established,
`E[<Z_k>] = exp(-k sigma^2/2)`: the tail of the chain flattens exponentially
with position, so that the larger `n` is, the more indistinguishable the
weights at the end are.

- **P1.** The fraction of the way to 1/N **grows** with `n`. Positive Spearman.
- **P2.** The difference between the best VQA and the best classical arm
  **decreases** with `n`.
- **P3.** At no size does the VQA beat the best classical arm by more than the
  initialisation noise floor measured in section 19, which is **0.120** of
  Sharpe.

## What would make this false, and why it is run

If there is a regime of `n` where the VQA **systematically** improves its
position against the classical arms, the scaling law is incomplete and that is
a publishable result in its own right, better than the current one. It is not
considered so improbable as not to measure it: the non-monotonicity of the
fraction across the five universes leaves real room for it to come out the
other way.

## What will NOT be done

- **No sizes will be added after seeing the results.** The grid is fixed above.
- **The best size will not be reported as a result.** The whole curve is
  reported.
- **The 40 new configurations enter the ledger** and raise the deflated
  threshold, like all the others.

---

# Pre-specification of the effort sweep, 2026-09-02

**Frozen before running it.** This commit contains the prediction and the
instruments, and no result.

## Why it exists: an objection of our own, and it is correct

The whole argument about **optimisation dynamics** has been tested with a
single optimiser (Adam), a single step size (0.01) and a single initialisation
(`randn`). The budget sweep explored one axis, but **only for the quantum
arm**: the matched classical controls, `control_cosine` and `control_tanh`,
were never swept. Concluding "there is no advantage" having explored a single
point of the optimisation space is precisely the kind of shortcut this work
denounces, committed in the opposite direction.

What is **not** in doubt is the expressivity: the output is a point of the
simplex of dimension `n-1` and no configuration of the optimiser can change
that. What is tested here is the only thing that remains open, which is whether
the circuit has a better **inductive bias** or is **easier to train**.

## The rule that makes the result mean something

**Everything that is given to the circuit is given to its control.** Same
optimiser, same step size, same initialisation, same restarts, same budget.
Tuning the quantum arm and leaving the classical one in its default
configuration would find an advantage that would be one of tuning, not of
method.

And **the budget is counted in evaluations of the cost function, not in
steps**: Adam with central differences spends `2n+1` per step and SPSA spends
two, so that matching steps would hand the experiment to SPSA by a factor of
`n`. The hundred steps of the article with nine assets are **1,901
evaluations**.

## The grid, fixed

| axis | values |
|---|---|
| Arms | `vqc_L1_chain` (the audited one), `control_cosine`, `control_tanh` |
| Optimiser | Adam, SPSA, Nelder-Mead |
| Step size | Adam 0.003 / 0.01 / 0.03 / 0.1; SPSA 0.05 / 0.2; Nelder-Mead does not use it |
| Budget | **200, 2,000, 20,000** evaluations |
| Initialisation | `randn`, `small` (sigma 0.1), `uniform` (**warm start exactly at 1/N**) |
| Restarts | 1 and 8, **dividing** the budget, chosen by training cost |
| Windows | 12, spread over the sector universe 2004-2024 |

The `uniform` initialisation deserves to be recorded: with `theta_i = pi/2` the
map gives exactly the equal-weight portfolio, so that the circuit **starts at
the portfolio it has to beat**. It is the best opportunity it can be given.

## Stage 2, declared now so that it is not a later addition

From stage 1 comes **one configuration per arm**, the one with the lowest
**mean training cost**. Never the one with the best out-of-sample result:
selecting by that is the error the work denounces. Those configurations, and
only those, go on to the full backtest with the Ledoit-Wolf test.

## Prediction, declared before measuring

- **P1 (trainability).** With the best configuration of each, the circuit does
  **not** attain a better mean training cost than the best of its two controls.
- **P2 (transfer).** Even if it attained it, the out-of-sample advantage will
  not exceed the initialisation noise floor measured in section 19, **0.120**
  of Sharpe.
- **P3 (the warm start).** Starting from 1/N will not produce a portfolio that
  beats 1/N out of sample consistently across windows.

## What would make it false, and why it is run

If the circuit trains better **and** that transfers out of sample above the
noise floor, then the construction has a useful inductive bias that only
appears when well optimised. It would be a result **better than the current
one** and would change the conclusion of the article from "it contributes
nothing" to "it contributes nothing as it is used, but it does when optimised
in this way".

It is declared that the objection that motivates this experiment is reasonable
and that the result is not decided: the axis of the optimiser is real and was
unexplored.

## What will NOT be done

- No values will be added to the grid after seeing the results.
- No configuration will be selected by its out-of-sample result.
- The circuit will not be tuned without tuning its controls identically.
- The new configurations enter the ledger and raise the deflated threshold.
