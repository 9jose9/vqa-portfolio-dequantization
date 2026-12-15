# Reachability and benchmarking limits of a one-layer quantum portfolio readout

Code, derived data and analysis protocol for the article of the same title by
José Requena Martínez and José Manuel Zurita López (University of Granada),
under review at *Quantum Machine Intelligence*.

## What the article studies

One construction for variational quantum portfolio weights: a single layer of
`RY` rotations on a product state followed by a directed CNOT chain, whose
Pauli-Z expectation values are carried to long-only weights by `w ∝ (1 − z)/2`,
for a fixed assignment of assets to qubits and without conditioning on market
state.

- **Closed form.** The readout is `⟨Z_k⟩ = ∏_{i≤k} cos θ_i`, verified against
  state-vector and density-matrix simulators and along a two-year backtest.
- **Reachable set.** Because `|⟨Z_k⟩|` cannot increase along the chain, only a
  small part of the simplex is reachable for a fixed asset order. The article
  characterises that set, estimates its size, and computes the optimum over it.
- **Noise.** Under single-qubit depolarising noise the readout contracts
  position by position, which sends the portfolio to equal weighting in the
  fully mixed limit.
- **Benchmarking.** Across five universes, no quantum variant survives
  multiplicity correction against the equal-weight portfolio. The search is
  accounted for with a ledger of 2,145 configurations, counted from the grids of
  the experiments; `REPRODUCE.md` lists where it differs from the stored files.

The conclusions concern the construction analysed. Conditional policies and
discrete (QUBO) formulations are outside their scope. The article states its
limitations in full; this page does not replace it.

## Repository layout

```
vqaudit/      library: circuits and closed forms, weight map, classical
              baselines, optimisers, backtest engine, noise model, reachable
              set, statistical tests and deflation
scripts/      one script per experiment or check; most read data/ and write
              results/
tests/        test suite (299 tests)
results/      derived datasets behind every table and figure (see results/README.md)
figures/      figures of the article, generated from results/
data/         instructions and checksums for the price snapshot (see data/README.md)
ANALYSIS_PLAN.md, PRESPECIFICATION_*.md
              protocol documents written before the experiments they govern
```

## Installation

Python 3.10 or later.

```bash
pip install -r requirements-lock.txt   # the pinned versions
pip install -e ".[dev]"
pytest -q
```

The test suite needs no price data and runs in about a minute. One of its
files, `tests/test_stored_results.py`, checks figures quoted in the article
against the files in `results/`, and another, `tests/test_article_tables.py`,
does the same with its tables. `REPRODUCE.md` maps every table and figure of the article to
its result files and to the command that writes them.

## Protocol documents

The analysis plan and the five pre-specifications were written before the
experiments they govern, and each was committed before the commit that contains
its results. They were not deposited with an external registry, so the ordering
can be checked against the history of this repository but has no independent
timestamp. For that reason the article says *specified before execution* and
does not claim a pre-registration.

No result file precedes the analysis plan in the history. The first ones, for
the 15-asset universe (`permutation_u15.csv`, `budget_sweep_u15.csv`,
`random_tilt_u15.csv` and one backtest), were committed between ten and fifteen
minutes after it, on 24 August 2026. They were run after the plan was written;
they are short runs outside the batteries, which came later.

Three of them (`ANALYSIS_PLAN.md`, `PRESPECIFICATION_STRONG_VQA.md` and
`PRESPECIFICATION_REACHABLE_OPTIMUM.md`) were written in Spanish, the working
language of the project at the time, and are given here in an English
translation made on 14 December 2026. The translation is not the dated record:
each file names the commit that holds the original text, which remains in the
history of this repository.

| Document | Governs |
|---|---|
| `ANALYSIS_PLAN.md` | Primary metric, comparators, multiplicity correction, the universe-size sweep and the effort sweep, with an addendum recording deviations |
| `PRESPECIFICATION_STRONG_VQA.md` | The contrast of a strengthened variational arm against a threshold declared in advance |
| `PRESPECIFICATION_REACHABLE_OPTIMUM.md` | The decomposition of the training gap into representation and search, with three predictions, one of which failed |
| `PRESPECIFICATION_FINITE_SHOTS.md` | The backtests with the readout estimated from a finite number of shots, with four predictions, all of which held |
| `PRESPECIFICATION_SAMPLED_TRAINING.md` | The same backtests with the angles trained on sampled values by the parameter-shift rule, with four predictions, one of which failed |
| `PRESPECIFICATION_EXECUTION_DELAY.md` | The final analysis with the portfolio bought one trading day later, with four predictions, one of which failed |

Some passages of these documents and some comments in the history refer to an
internal results notebook (`findings.md`) that is not part of this repository;
the article supersedes it.

The addendum to `ANALYSIS_PLAN.md` says that Holm was applied to the secondary
metric "for months". The history of this repository shows nine days: the
correction was declared and first used on 24 August 2026, and the error was fixed
on 2 September 2026. The addendum is left as it was written.

On 14 December 2026 the history of this repository was filtered to remove the
drafts of the manuscript and the working notes that had been kept in a `docs/`
directory. No commit was dropped or reordered, and the dates, authors and
messages of the commits are unchanged, as are all code, results and protocol
files; only the commit identifiers differ from those of earlier copies.
Fifteen commits changed nothing but that directory. They remain in the history
as commits without changes, with their original dates and messages. Their
messages, and those of a few other commits that changed other files as well,
refer to a manuscript, its references or its submission, none of which is here. The tag
`submitted-qmi-2026-09-29` marks the state of the project when the article was
first submitted and points to one of them.

This repository was created as a fresh copy of that filtered history on
15 December 2026. The repository in which the work was carried out is kept
privately, together with the hosting service's record of when it received each
commit. That record places the analysis plan (24 August 2026), the strong-VQA
pre-specification (25 August) and the two sweep specifications (2 September)
within two minutes of their commits and before their results. Of the four
specifications written in December 2026, the first three were uploaded together
with their results, so only their commit dates order them. The fourth, on the
execution delay, was uploaded to this repository on 15 December 2026 at 15:44 UTC,
before the experiment was run. Access to that repository will
be given to the editor or the reviewers on request.

## Data

The price series are daily closing prices from Yahoo Finance and are not
redistributed. `data/README.md` explains how to retrieve them, gives the SHA-256
digests of the snapshot used, and explains why a fresh download will not match
it exactly. The derived datasets in `results/` are enough to check the tables
and figures of the article without the prices: `python scripts/report_tables.py`
prints the thirteen tables from them, and `tests/test_article_tables.py` compares
every stored cell with the printed one. `REPRODUCE.md` says which command needs
the prices.

## Citation

See `CITATION.cff`. The version used in the article, 1.0.0, is archived at Zenodo:
<https://doi.org/10.5281/zenodo.25248799>.

## Licence

Source code: MIT (`LICENSE`). Results, figures, protocol documents and
documentation: CC BY 4.0 (`LICENSE-CC-BY-4.0.md`). The manuscript is not part of
this repository.
